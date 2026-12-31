"""Checks engine/src/program/generate.cpp, engine/src/core/verify.cpp and engine/src/prefill/prefill.cpp for merge mistakes that still compile.

- every flag the server, the pool, the node agent, setup and the app put on the engine's command line is one its parser takes;
- every part of the parser's flag chain sets parsed the way the next part needs it;
- every Verifier gets its CUDA providers and the compiled engine before it starts;
- the prompt path counts a worker among the readers of its rows;
- a refill never skips the lent slot whose first bytes were wiped;
- what upstream does with the session on one GPU alone stays off while a worker holds the other layers;
- only gpu_fatal.hpp decides which error text is a fatal GPU error, on the main PC and on a worker;
- every window graph the Verifier launches is first selected in bp_state_, which says how its logits are read.

SOURCES is the code that builds or edits this engine's arguments. setup.py and `strata launch` are covered only by the command lines saved
in the config snapshot and by FROM_SETUP, the flags setup.py adds that the snapshot does not show. A flag in SOURCES that is not for this
parser goes in one of the lists below: another model family's engine (or an old spelling the server still reads or removes), the picture
reader, a flag the engine answers before its parser starts, or another program (the server, setup, the download and pool tools, git).

With STRATA_FLAGS_EXE set to a built strata, the same flags go through the real parser too. That needs no GPU and no model:

    STRATA_FLAGS_EXE=build/strata python3 terminal/serve/test_engine_flags.py
"""
import json
import os
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TERMINAL = ROOT / "terminal"
GENERATE = ROOT / "engine" / "src" / "program" / "generate.cpp"
VERIFY = ROOT / "engine" / "src" / "core" / "verify.cpp"
PREFILL = ROOT / "engine" / "src" / "prefill" / "prefill.cpp"

SOURCES = [
    *(p for d in ("serve", "serve/server_parts") for p in sorted((TERMINAL / d).glob("*.py"))
      if not re.match(r"test_|hy4_|inkling_|ling32_|nemochonk_|muse_|dsv41_|ds_pictures|images|lastrun|mcp_fake|fake_mask", p.name)),
    *(TERMINAL / "tools" / f"{n}.py" for n in ("stage_node", "stage_tune", "pool_estimate")),
    *(TERMINAL / "strata_control" / f"{n}.py" for n in ("setup_config", "drafting", "tune_knobs", "user_args", "conversation_cache_size",
                                                         "vram_fit", "gpu_fit", "arg_layers", "calibration", "mac_fit")),
    *(ROOT / "app" / "host" / "server" / f"native-{n}.mjs" for n in ("control", "resources", "user-args")),
]

OTHER_ENGINES = {"--context", "--cpu", "--ctx", "--device", "--dflash2", "--draft-max", "--draft-tokens", "--draft-window", "--dspark",
                 "--dspark-gguf", "--engram", "--expert-vram", "--gpu-ids", "--gpus", "--hy4-peer-device", "--hybrid-rows", "--lookup", "--max-ctx",
                 "--model", "--mtp-auto", "--mtp-dir", "--mtp-gguf", "--parallel", "--peer-direct", "--peer-pool", "--prefill-cpu-share",
                 "--reasoning-effort", "--spec-adaptive", "--threads", "--vision-device", "--vision-max-pixels", "--vision-mode", "--vision-shard",
                 "--vram-reserve"}
PICTURE_READER = {"--max-tokens", "--min-tokens", "--mmproj"}
BEFORE_THE_PARSER = {"--export-tokenizer", "--info", "--list-devices", "--plan-split", "--version"}
OTHER_PROGRAMS = {"--always", "--api-key", "--compat-bf16", "--config", "--data-dir", "--engine", "--facts-only", "--ff-only", "--host", "--json",
                  "--jsonl", "--members", "--porcelain", "--port", "--rollback-engine", "--root", "--src", "--tags", "--update"}
FROM_SETUP = {"--embd-gguf", "--peer-reserve-mib", "--remote-expert-opt"}
OTHER = OTHER_ENGINES | PICTURE_READER | BEFORE_THE_PARSER | OTHER_PROGRAMS


def engine_source(path: Path = GENERATE) -> str:
    """A C++ source without its comments, on the same line numbers."""
    return re.sub(r"""("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])')|//[^\n]*|/\*.*?\*/""", lambda m: m[1] or "\n" * m[0].count("\n"),
                  path.read_text(encoding="utf-8", errors="replace"), flags=re.S)


def flag_chain(src: str) -> str:
    start, end = src.find("bool parsed = true;"), src.find('"unknown argument: %s')
    if not 0 <= start < end:
        raise AssertionError("the flag parser is no longer found in generate.cpp (update flag_chain)")
    return src[start:end]


def flags_in(text: str) -> set[str]:
    return set(re.findall(r'\ba == "(--[a-z0-9-]+)"', text))


def lost_parts(chain: str) -> list[str]:
    """The middle parts of the chain that do not set parsed again: a flag matched there ends as "unknown argument"."""
    return [part for part in chain.split("if (!parsed) {")[1:-1] if not part.lstrip().startswith("parsed = true;")]


def every_build(chain: str) -> str:
    """The chain without the lines inside an #if. Of an #if and its #else that take the same flags, the #else lines stay."""
    chain = re.sub(r"^\s*#\s*if[^\n]*\n((?:(?!^\s*#).)*)^\s*#\s*else[^\n]*\n((?:(?!^\s*#).)*)^\s*#\s*endif[^\n]*\n",
                   lambda m: m[2] if flags_in(m[1]) and flags_in(m[1]) == flags_in(m[2]) else m[0], chain, flags=re.M | re.S)
    lines, depth = [], 0
    for line in chain.splitlines():
        directive = re.match(r"\s*#\s*(if|endif)", line)
        if directive:
            depth += 1 if directive[1] == "if" else -1
        elif depth == 0:
            lines.append(line)
    return "\n".join(lines)


def value_counts(chain: str) -> dict[str, int]:
    """Each flag the parser takes in every build, with the number of values it reads."""
    branches = re.split(r"^ {8}(?:else )?if \((?=a == )", every_build(chain), flags=re.M)[1:]
    return {flag: len(re.findall(r"\bnext\(", branch)) for branch in branches for flag in flags_in(branch)}


def snapshot_flags() -> set[str]:
    """The flags of every command line in the config snapshot: what setup, `strata launch` and the app save and start."""
    flags = set()
    for path in (TERMINAL / "tests" / "snapshot" / "golden").rglob("*.json"):
        for entry in json.loads(path.read_text(encoding="utf-8"))["entries"].values():
            for args in ((entry.get("config_file") or {}).get("args"), (entry.get("engine") or {}).get("argv")):
                flags |= {a for a in args or [] if a.startswith("--")}
    return flags


def sent_flags() -> set[str]:
    """The flags in SOURCES, FROM_SETUP and the snapshot, without OTHER and the options the sources define for their own command line."""
    flags = snapshot_flags() | FROM_SETUP
    for path in SOURCES:
        text = re.sub(r'add_argument\((?:\s*"[^"]*",?)+', "", path.read_text(encoding="utf-8"))
        flags |= set(re.findall(r"""["'](--[a-z][a-z0-9-]*)=?["']""", text))
    return flags - OTHER


def skip_other_arm(code: str, at: int) -> int:
    """Where the #if of the #else at `at` starts: going back from a line under an #else, the lines above it are not in the same build."""
    depth = 0
    for line in reversed(list(re.finditer(r"^\s*#\s*(if|endif)", code[:at], flags=re.M))):
        depth += 1 if line[1] == "endif" else -1
        if depth < 0:
            return line.start()
    return at


def verifier_starts(src: str, bind: str) -> dict[str, bool]:
    """Each Verifier::init call, and whether the call `bind` comes before it on the same object in the same block."""
    code = re.sub(r"""("|')(?:\\.|(?!\1)[^\\\n])*\1""", '""', src)
    names = "|".join(sorted({*re.findall(r"\bVerifier[&*]? (\w+)(?: =|;)", code),
                             *re.findall(r"(\w+) = std::make_unique<[\w:]*\bVerifier>", code)}))
    starts = {}
    for call in re.finditer(rf"(?<![\w.>])((?:\w+(?:\.|->))*(?:{names})(?:\.|->))init\(", code):
        start, depth = call.start(), 0
        while depth >= 0:
            start -= 1
            if code.startswith("#else", start):
                start = skip_other_arm(code, start)
            depth += {"}": 1, "{": -1}.get(code[start], 0)
        line = code.count("\n", 0, call.start()) + 1
        starts[f"generate.cpp:{line}: {call[0]}"] = f"{call[1]}{bind}(" in code[start:call.start()]
    return starts


def window_launches(src: str) -> dict[str, bool]:
    """Each launch of a window graph in verify.cpp, and whether its function selects a graph in bp_state_ before it. A commit graph
    (commit_*, it->second) and the graph that saves a window's rows (save_bm_) write no logits, so they are left out."""
    launches = {}
    for call in re.finditer(r"\b(?:cudaGraphLaunch\(|launch_o\.emplace\()(?!commit_|save_bm_|it->second)(\w+)", src):
        body = src[src.rfind("\n}\n", 0, call.start()):call.start()]
        launches[f"verify.cpp:{src.count(chr(10), 0, call.start()) + 1}: {call[0]}"] = "bp_state_.select_" in body
    return launches


class EngineSource(unittest.TestCase):
    def test_the_parts_of_the_flag_chain_set_parsed(self):
        """The flag parser is one else-if chain cut into parts for MSVC's nesting limit. A middle part starts with parsed = true, and every
        part but the last ends with parsed = false; without that the flags of the later parts are ignored without a word."""
        chain = flag_chain(engine_source())
        self.assertEqual([re.search(r"if \(a == .*", part)[0] for part in lost_parts(chain)], [], "parts without parsed = true")
        unended = [part for part in chain.split("if (!parsed) {")[:-1] if "else parsed = false;" not in part]
        self.assertEqual([re.search(r"if \(a == .*", part)[0] for part in unended], [], "parts without else parsed = false")

    def test_the_parser_takes_every_flag_it_is_sent(self):
        """Only the --loop-* flags may be missing from some builds."""
        chain = flag_chain(engine_source())
        sent = sent_flags()
        for must in ("--pack", "--remote-stage", "--stage-worker", "--tail-role-token", "--vram-reserve-mib"):
            self.assertIn(must, sent, "the search no longer finds this flag (update this test)")
        taken = flags_in(every_build(chain)) | {flag for flag in flags_in(chain) if flag.startswith("--loop-")}
        self.assertEqual(sorted(sent - taken | sent & flags_in("".join(lost_parts(chain)))), [],
                         "the engine's parser refuses these flags, in some builds or in all "
                         "(one that is not for this parser goes in the lists at the top)")

    def test_every_verifier_has_its_providers(self):
        starts = verifier_starts(engine_source(), "bind_providers")
        self.assertTrue(starts, "no Verifier::init call found (update this test)")
        self.assertEqual([call for call, bound in starts.items() if not bound], [],
                         "a CUDA engine does not start if Verifier::init runs without bind_providers")

    def test_every_verifier_has_the_compiled_engine(self):
        """Without bind_compiled_engine a Verifier starts and runs, but not by the plan the engine printed at its start."""
        starts = verifier_starts(engine_source(), "bind_compiled_engine")
        self.assertTrue(starts, "no Verifier::init call found (update this test)")
        self.assertEqual([call for call, bound in starts.items() if not bound], [])

    def test_a_refill_never_skips_the_wiped_slot(self):
        """scrub_loan_boundary wipes the first 512 bytes of slot first_now before refill_issue looks for slots the prompt path left alone.
        If first_now counts as one of them, that expert stays wiped and the text after a long prompt can be wrong."""
        src = engine_source()
        start = src.index("auto refill_issue = ")
        body = src[start:src.index("auto refill_wait = ", start)]
        self.assertEqual((body.count("slot > p.first_now"), body.count("slot >= p.first_now")), (2, 0))
        self.assertLess(body.index("scrub_loan_boundary(p.first_now"), body.index("slot > p.first_now"))

    def test_a_worker_session_is_never_put_back_on_one_side(self):
        """A side request held in place and a dropped window put back only this process's layers. A worker ran them too, so its half would differ."""
        self.assertRegex(engine_source(), r"if \(side_req_inplace_on && stages\.empty\(\) && !remote_main && ")
        self.assertRegex(engine_source(VERIFY), r"bool Verifier::commit_deferred\(\) const \{[^}]*?if \(last_t_ < 1 \|\| remote_run_\) return false;")

    def test_the_prompt_path_knows_that_a_worker_reads_its_rows(self):
        """With STRATA_PF_SKIP_DEAD_R16_UNPACK=1 a chunk's rows are not written out when nothing reads them. The worker reads them through
        remote_send, and without it in that list it gets the rows of an earlier chunk."""
        readers = re.search(r"const bool r_consumer_after_chunk =(.*?);", engine_source(PREFILL), re.S)[1]
        self.assertIn("(bool) remote_send ||", readers)

    def test_only_gpu_fatal_hpp_decides_what_a_fatal_gpu_error_is(self):
        """Phrases of its own in exit_if_gpu_fatal would end the main engine for a worker's GPU. Without hs.failed a worker keeps running after its GPU failed."""
        src = engine_source()
        body = src[src.index("static void exit_if_gpu_fatal("):]
        body = body[:body.index("\n}\n")]
        self.assertEqual((body.count("gpu_fatal_text("), body.count("exit_gpu_fatal("), "launch failure" in body), (2, 3, False))
        self.assertRegex(src, r"hs\.failed = \[\]\(const std::string& e\) \{\s*exit_if_gpu_fatal\(e\);\s*if \(strata::program::worker_fatal_text\(e\)\) strata::program::end_worker\(e\);")
        self.assertIn("g_stage_worker = true;", src)

    def test_every_window_graph_is_selected(self):
        """The first check only sees whether a function selects a graph at all, so the launches and the selections are counted too."""
        src = engine_source(VERIFY)
        launches = window_launches(src)
        self.assertTrue(any("fl_exec_" in launch for launch in launches), "the pipelined launch is not found (update this test)")
        self.assertEqual([launch for launch, selected in launches.items() if not selected], [],
                         "without bp_state_.select_* before the launch the logits can be those of an older window")
        self.assertEqual((len(launches), src.count("bp_state_.select_")), (7, 9),
                         "a launch or a selection is new or gone: check that each launch has its own, then update the numbers")


@unittest.skipUnless(os.environ.get("STRATA_FLAGS_EXE"), "needs STRATA_FLAGS_EXE: a built strata")
class EngineParser(unittest.TestCase):
    def run_engine(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([os.path.abspath(os.environ["STRATA_FLAGS_EXE"]), *args, "--help"], capture_output=True, text=True,
                              errors="replace", stdin=subprocess.DEVNULL, timeout=60)

    def test_the_built_parser_takes_every_flag_it_is_sent(self):
        """--help exits with 0 after the flags before it are read. Exit 2 is fine too: the flag is known but refuses the value 1."""
        self.assertEqual(self.run_engine().returncode, 0, "the engine does not start here")
        self.assertIn("unknown argument: --no-such-flag", self.run_engine("--no-such-flag").stderr)
        counts = value_counts(flag_chain(engine_source()))
        for flag in sorted(flag for flag in sent_flags() if not flag.startswith("--loop-")):
            with self.subTest(flag):
                done = self.run_engine(flag, *["1"] * counts[flag])
                self.assertEqual(re.findall(r"(?m)^unknown argument: .*", done.stderr), [])
                self.assertIn(done.returncode, (0, 2), done.stderr[-500:])


if __name__ == "__main__":
    unittest.main()
