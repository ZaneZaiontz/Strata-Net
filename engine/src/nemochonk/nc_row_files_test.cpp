// engine/src/nemochonk/nc_row_files_test.cpp - the --dump-rows files (nc_row_files.hpp), no GPU: what is written is
// read back, a second run starts new files, and blocks that are not loaded and damaged steps are refused.
#include "nc_row_files.hpp"

#include <cstdio>

using namespace strata::nemochonk;

namespace {
int g_fail = 0;

/// Counts a failure and prints which check it was.
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

/// The floats in the file of `block`.
std::vector<float> rows_in(const std::string& dir, int block) {
    std::ifstream f(nc_rows_path(dir, block), std::ios::binary);
    std::vector<float> out;
    for (float v = 0; f.read(reinterpret_cast<char*>(&v), sizeof(v));) out.push_back(v);
    return out;
}
}  // namespace

int main() {
    const std::string dir = (std::filesystem::temp_directory_path() / "nc_row_files_test").string();
    std::filesystem::remove_all(dir);
    std::string err;
    std::vector<NcRowStep> steps;
    check(!nc_read_steps(dir, steps, err) && !err.empty(), "missing steps are refused");

    const float a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const int ids[3] = {5, 6, 7};
    NcRowDump dump;
    for (int run = 0; run < 2; ++run) {
        check(dump.open(dir, {8, 23}, 0, 40, err), "the whole model");
        check(dump.wants(8) && dump.wants(23) && dump.wants(40) && !dump.wants(9), "the boundaries that are saved");
        check(dump.add_step(0, ids, 3, err) && dump.add_step(3, ids + 1, 1, err), "steps are written");
        check(dump.add_rows(23, a, 3, err) && dump.add_rows(23, a + 3, 1, err), "rows are written");
    }
    dump.close();
    check(rows_in(dir, 23) == std::vector<float>(a, a + 4), "the rows of both writes, of the second run only");
    check(nc_read_steps(dir, steps, err) && steps.size() == 2, "steps are read back");
    check(steps.size() == 2 && steps[0].pos == 0 && steps[0].ids == std::vector<int>({5, 6, 7}) && steps[1].pos == 3 &&
              steps[1].ids == std::vector<int>({6}), "positions and token ids");

    check(nc_rows_refusal(dir, 23, steps, 1).empty(), "a row file as long as its steps");
    check(!nc_rows_refusal(dir, 23, steps, 2).empty(), "a row file that is too short is refused");
    check(!nc_rows_refusal(dir, 23, {steps[0]}, 1).empty(), "a row file that is too long is refused");
    check(!nc_rows_refusal(dir, 9, steps, 1).empty(), "a missing row file is refused");

    check(nc_same_folder(dir, dir + "/") && nc_same_folder(dir + "/new", dir + "/a/../new"), "one folder, two names");
    check(!nc_same_folder(dir, dir + "/new"), "two folders");

    check(!dump.open(dir, {8}, 23, 40, err), "a block before the range is refused");
    check(!dump.open(dir, {40}, 23, 40, err), "a block after the range is refused");
    check(dump.open(dir, {}, 23, 40, err) && dump.add_step(0, ids, 3, err), "later blocks save no steps");
    dump.close();
    check(nc_read_steps(dir, steps, err) && steps.size() == 2, "and leave the saved ones alone");

    std::ofstream(nc_steps_path(dir)) << "0 5 x\n";
    check(!nc_read_steps(dir, steps, err), "a damaged step is refused");
    std::filesystem::remove_all(dir);
    std::printf("nc_row_files_test: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
