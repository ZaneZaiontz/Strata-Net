// engine/src/nemochonk/nc_row_files.hpp - the files of --dump-rows and --replay-rows: the residual streams at chosen
// block boundaries and the steps they came from.  Header-only, no GPU: nc_row_files_test.cpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace strata::nemochonk {

/// One forward pass of the saved run: its first position and its token ids.
struct NcRowStep {
    int pos = 0;
    std::vector<int> ids;
};

/// The file of the rows that enter `block`; for the model's block count, the rows that leave the last block.
inline std::string nc_rows_path(const std::string& dir, int block) {
    char name[32];
    std::snprintf(name, sizeof(name), "rows_%02d.bin", block);
    return (std::filesystem::path(dir) / name).string();
}

/// The file of the saved run's steps, one line each: the position, then the token ids.
inline std::string nc_steps_path(const std::string& dir) {
    return (std::filesystem::path(dir) / "steps.txt").string();
}

/// Writes the files.  Every write is flushed and checked, so a full drive ends the run instead of cutting a file short.
class NcRowDump {
public:
    /// Starts new files in `dir` for the rows entering each block of `at` and those leaving [begin, end), and for the
    /// steps when the range starts at block 0.
    bool open(const std::string& dir, const std::vector<int>& at, int begin, int end, std::string& err) {
        close();
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        dir_ = dir;
        for (const int b : at) {
            if (b < begin || b >= end) {
                err = "--dump-rows-at " + std::to_string(b) + " is not a loaded block";
                return false;
            }
            rows_[b].open(nc_rows_path(dir, b), std::ios::binary);
        }
        rows_[end].open(nc_rows_path(dir, end), std::ios::binary);
        if (begin == 0) steps_.open(nc_steps_path(dir));
        bool ok = begin != 0 || steps_.is_open();
        for (const auto& f : rows_) ok = ok && f.second.is_open();
        if (!ok) err = "--dump-rows: cannot create files in " + dir;
        return ok;
    }

    void close() {
        rows_.clear();
        steps_ = std::ofstream();
    }

    /// True when the rows entering `block` are to be saved.
    bool wants(int block) const { return rows_.count(block) != 0; }

    /// Adds `n` floats to the file of `block`, for which wants() must be true.
    bool add_rows(int block, const float* rows, size_t n, std::string& err) {
        std::ofstream& f = rows_[block];
        f.write(reinterpret_cast<const char*>(rows), (std::streamsize)(n * sizeof(float)));
        return flushed(f, err);
    }

    /// Adds a step of `T` tokens at `pos` when steps are saved; `ids` is nullptr for image rows, saved as -1.
    bool add_step(int pos, const int* ids, int T, std::string& err) {
        if (!steps_.is_open()) return true;
        steps_ << pos;
        for (int i = 0; i < T; ++i) steps_ << ' ' << (ids ? ids[i] : -1);
        steps_ << '\n';
        return flushed(steps_, err);
    }

private:
    bool flushed(std::ofstream& f, std::string& err) {
        f.flush();
        if (!f) err = "--dump-rows: cannot write to " + dir_;
        return (bool)f;
    }

    std::string dir_;
    std::map<int, std::ofstream> rows_;
    std::ofstream steps_;
};

/// Reads the steps saved in `dir`; false with `err` when the file is missing, empty or damaged.
inline bool nc_read_steps(const std::string& dir, std::vector<NcRowStep>& steps, std::string& err) {
    steps.clear();
    std::ifstream f(nc_steps_path(dir));
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream in(line);
        NcRowStep s;
        in >> s.pos;
        for (int id = 0; in >> id;) s.ids.push_back(id);
        if (!in.eof() || s.ids.empty()) {
            err = "damaged line " + std::to_string(steps.size() + 1) + " in " + nc_steps_path(dir);
            return false;
        }
        steps.push_back(std::move(s));
    }
    if (steps.empty()) err = "no steps in " + nc_steps_path(dir);
    return !steps.empty();
}

/// Why the rows entering `block` in `dir` cannot be those of `steps`, `row_floats` floats a row; empty when they can.
/// Two runs of the same length are not told apart.
inline std::string nc_rows_refusal(const std::string& dir, int block, const std::vector<NcRowStep>& steps,
                                   size_t row_floats) {
    const std::string path = nc_rows_path(dir, block);
    std::error_code ec;
    const uintmax_t have = std::filesystem::file_size(path, ec);
    if (ec) return "cannot read " + path;
    uintmax_t rows = 0;
    for (const NcRowStep& s : steps) rows += s.ids.size();
    const uintmax_t need = rows * row_floats * sizeof(float);
    if (have == need) return {};
    return path + " has " + std::to_string(have) + " bytes, its steps need " + std::to_string(need) +
           ": it is cut short or from another run";
}

/// True when both names lead to the same folder, whether or not it exists.
inline bool nc_same_folder(const std::string& a, const std::string& b) {
    std::error_code ea, eb;
    const auto full = [](const std::string& p, std::error_code& ec) {
        return std::filesystem::weakly_canonical(std::filesystem::absolute(std::filesystem::path(p) / "x"), ec);
    };
    return full(a, ea) == full(b, eb) && !ea && !eb;
}

}  // namespace strata::nemochonk
