"""strata-nemochonk --version, --plan-sizes on a tiny GGUF, and --plan-split beside strata's answer. Needs no GPU and no model, but numpy (gguf_writer).

    STRATA_NEMOCHONK_EXE=build/nemochonk/strata-nemochonk STRATA_PLAN_EXE=build/strata python3 engine/tests/nemochonk/test_plan.py

Without STRATA_PLAN_EXE, a strata that runs --plan-split, only the comparison with it is skipped.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "terminal" / "tools"))
import gguf_writer  # noqa: E402
import pool_estimate  # noqa: E402

EXE = os.environ.get("STRATA_NEMOCHONK_EXE", "")
PLAN_EXE = os.environ.get("STRATA_PLAN_EXE", "")
TYPES = {"F32": (0, 1, 4), "Q4_K": (12, 256, 144), "BF16": (30, 1, 2), "MXFP4": (39, 32, 17), "IQ2_XXS": (16, 256, 66)}
DIM, EXPERTS, LATENT, INNER, KEY, INDEX_KEY, VOCAB = 256, 4, 256, 512, 32, 16, 100
GDP_STATE = 7 * ((32 + 96 + 48) * 3 * 2 + 2 * 8 * 16 * 4)


def size(kind: str, *dims: int) -> int:
    _, block, block_bytes = TYPES[kind]
    count = 1
    for d in dims:
        count *= d
    return count // block * block_bytes


def tiny_gguf(path: Path, experts: str = "Q4_K") -> Path:
    """Four blocks: a dense one, an attention block with MXFP4 experts, one without a feed-forward part, and one with `experts` experts."""
    w = gguf_writer.GGUFWriter()
    w.add("general.architecture", "nemochonk")
    for key, value in {"block_count": 4, "embedding_length": DIM, "expert_count": EXPERTS, "expert_used_count": 2, "moe_latent_size": LATENT,
                       "vocab_size": VOCAB, "attention.head_count": 4, "attention.key_length": KEY, "attention.indexer.key_length": INDEX_KEY,
                       "hyper_connection.count": 3, "ssm.group_count": 2, "ssm.state_size": 16, "ssm.time_step_rank": 2,
                       "ssm.inner_size": 16}.items():
        w.add("nemochonk." + key, value, "u32")
    w.add("nemochonk.feed_forward_length", [512, 0, 0, 0])
    w.add("nemochonk.expert_feed_forward_length", [0, INNER, 0, INNER])
    w.add("nemochonk.attention.head_count_kv", [0, 1, 0, 0])
    for name, kind, *dims in (
            ("token_embd.weight", "BF16", DIM, VOCAB), ("output.weight", "BF16", DIM, VOCAB), ("output_norm.weight", "F32", DIM),
            ("blk.0.ffn_up.weight", "Q4_K", DIM, 512), ("blk.1.attn_q.weight", "MXFP4", DIM, 128), ("blk.2.attn_output.weight", "BF16", 16, DIM),
            ("blk.3.attn_norm.weight", "F32", DIM),
            ("blk.1.ffn_up_exps.weight", "MXFP4", LATENT, INNER, EXPERTS), ("blk.1.ffn_down_exps.weight", "MXFP4", INNER, LATENT, EXPERTS),
            ("blk.3.ffn_up_exps.weight", experts, LATENT, INNER, EXPERTS), ("blk.3.ffn_down_exps.weight", experts, INNER, LATENT, EXPERTS)):
        w.tensors.append(gguf_writer._Tensor(name, dims, kind, bytes(size(kind, *dims))))
    with mock.patch.object(gguf_writer, "TYPE_IDS", {k: v[0] for k, v in TYPES.items()}):
        return w.write(path)


def run(exe: str, *args) -> subprocess.CompletedProcess:
    return subprocess.run([exe, *map(str, args)], capture_output=True, text=True, timeout=60)


def sizes(model: Path, *args) -> dict:
    """The --plan-sizes lines as numbers, a list where a line has one value per block."""
    r = run(EXE, "--model", model, *args, "--plan-sizes")
    if r.returncode:
        raise AssertionError(r.stderr)
    lines = dict(line.split("=") for line in r.stdout.splitlines())
    return {k: [int(x) for x in v.split(",")] if "," in v else int(v) for k, v in lines.items()}


@unittest.skipUnless(EXE, "needs STRATA_NEMOCHONK_EXE: a built strata-nemochonk")
class PlanTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.model = tiny_gguf(self.dir / "tiny.gguf")

    def test_the_sizes_are_the_headers(self):
        got = sizes(self.model, "--ctx", 1000, "--chunk", 64)
        mxfp4 = size("MXFP4", LATENT, INNER) + size("MXFP4", INNER, LATENT)
        q4 = size("Q4_K", LATENT, INNER) + size("Q4_K", INNER, LATENT)
        self.assertEqual((got["layers"], got["experts"]), (4, EXPERTS))
        self.assertEqual(got["slot_bytes"], [0, mxfp4, 0, q4])
        self.assertEqual(got["layer_arena_bytes"], [0, mxfp4 * EXPERTS, 0, q4 * EXPERTS])
        self.assertEqual(got["session_layer_bytes"], [
            size("Q4_K", DIM, 512) + GDP_STATE, 2 * DIM * 128 + 1000 * (4 * KEY + 2 * INDEX_KEY),
            size("BF16", 16, DIM) + GDP_STATE, size("F32", DIM) + GDP_STATE])
        self.assertEqual((got["row_bytes"], got["prompt_row_bytes"], got["drafter_rows"]), (3 * DIM * 4, 3 * DIM * 4, 0))
        self.assertEqual((got["kv_host_layer"], got["vram_keep_main_mib"] - got["vram_keep_node_mib"]), (0, 1))
        self.assertEqual(got["cache_token_bytes"], [0, 4 * KEY + 2 * INDEX_KEY, 0, 0])
        longer = sizes(self.model, "--ctx", 1000, "--chunk", 1024)
        self.assertEqual((longer["session_base_bytes"], got["session_base_bytes"]), (0, 0))
        self.assertGreater(longer["vram_keep_node_mib"], got["vram_keep_node_mib"])

    def test_the_pools_names_of_the_flags(self):
        pool = ("--serve", "--native", self.model, "--max-context", 1000, "--prefill", 64, "--vram-reserve-mib", 1024, "--vram-reserve-later-mib", 512,
                "--gpu", "1,0", "--layer-split", "1,2", "--split-device", 1, "--remote-stage", "192.0.2.1:7841", "--mtp", 0)
        own = ("--model", self.model, "--ctx", 1000, "--chunk", 64, "--vram-reserve-gb", 1, "--vram-reserve-later-mib", 512)
        self.assertEqual(run(EXE, *pool, "--plan-sizes").stdout, run(EXE, *own, "--plan-sizes").stdout)

    def test_gpu_says_that_it_overrides_the_environment(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "7", "HIP_VISIBLE_DEVICES": "7"}):
            for cards, times in ((1, 1), (7, 0)):
                r = run(EXE, "--model", self.model, "--gpu", cards, "--plan-sizes")
                self.assertEqual(r.stderr.count(f"warning: --gpu {cards} overrides "), times)

    def test_a_split_that_cannot_run_is_refused_before_the_load(self):
        main = ("--serve", "--native", self.model, "--split-device", 0, "--remote-stage", "192.0.2.1:7841", "--layer-split")
        worker = ("--serve", "--native", self.model, "--stage-worker", 7841)
        for args, why in (((*main, 4), "rising cuts from 1 to 3"), ((*main, 2, "--lookup", 3), "strata generate: remote stage: "),
                          ((*main, 2, "--elastic", 1), "--elastic and --mtp"), ((*main, 2, "--mtp", 1), "--elastic and --mtp"),
                          ((*main, 2, "--stage-worker", 7841), "exclude each other"), ((*main, 2, "--port", 8080), "do not work with --port"),
                          ((*main, 2, "--gpu-ids", 1), "--gpu-ids does not work with --layer-split"),
                          (("--native", self.model, "--gpus", 2, "--gpu", "0,1"), "--gpus does not work with --gpu"),
                          (worker, "needs --stage-begin K, 1 to 3"), ((*worker, "--stage-begin", 2, "--stage-end", 3), "no --stage-end"),
                          (("--native", self.model, "--stage-worker", 7841, "--stage-begin", 2), "needs --serve"),
                          ((*main, 2), "strata generate: remote stage: ")):
            with self.subTest(args=args[2:]), mock.patch.dict(os.environ):
                os.environ.pop("STRATA_STAGE_TLS", None)
                r = run(EXE, *args)
                self.assertEqual((r.returncode, r.stdout), (2, ""))
                self.assertIn(why, r.stderr)

    def test_the_version_is_the_release(self):
        release = (Path(__file__).resolve().parents[3] / "LINK_VERSION").read_text(encoding="utf-8").strip()
        self.assertEqual(run(EXE, "--version").stdout, f"strata-nemochonk {release}\n")

    def test_the_pools_reader_takes_the_lines(self):
        got = pool_estimate.engine_facts(EXE, {"args": ["--model", str(self.model)]}, set())
        self.assertEqual(len(got), 5)

    def test_experts_the_engine_does_not_load_are_refused(self):
        r = run(EXE, "--plan-sizes", "--model", tiny_gguf(self.dir / "iq.gguf", "IQ2_XXS"))
        self.assertEqual((r.returncode, r.stdout), (1, ""))
        self.assertIn("unsupported GGUF expert types 16 and 16 in blk.3", r.stderr)

    def test_mtp_and_a_missing_file_are_refused(self):
        for args, why in ((("--model", self.model, "--mtp", 1), "--mtp is not counted"), (("--model", self.dir / "none.gguf"), "does not exist")):
            r = run(EXE, "--plan-sizes", *args)
            self.assertEqual((r.returncode, r.stdout), (1, ""))
            self.assertIn(why, r.stderr)
        self.assertEqual(run(EXE, "--plan-sizes", "--model", self.model, "--mtp", 0).returncode, 0)

    def facts(self, text: str) -> Path:
        path = self.dir / "facts.txt"
        path.write_text(text, encoding="utf-8")
        return path

    def model_facts(self) -> str:
        lines = run(EXE, "--model", self.model, "--plan-sizes").stdout.splitlines()
        return "\n".join(x for x in lines if not x.startswith(("vram_keep_", "kv_host_layer=", "cache_token_bytes="))) + "\nmiss_ms=0\n"

    def test_the_sizes_are_facts_the_planner_takes(self):
        pcs = "node=a vram_room=9000000000 ram_room=1000000 layer_ms=1\nnode=b vram_room=9000000000 ram_room=1200000 layer_ms=1\n"
        r = run(EXE, "--plan-split", self.facts(self.model_facts() + pcs))
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertIn(json.loads(r.stdout)["at"], ([2], [3]))
        r = run(EXE, "--plan-split", self.facts("profile=x experts=4\n" + self.model_facts().replace("experts=4\n", "") + pcs))
        self.assertEqual((r.returncode, r.stdout), (2, ""))
        self.assertIn("reads no profile", r.stderr)

    @unittest.skipUnless(PLAN_EXE, "needs STRATA_PLAN_EXE: a strata that runs --plan-split")
    def test_the_answer_is_stratas(self):
        for room, code in ((1200000, 0), (1000, 3), ("bad", 2)):
            path = self.facts(self.model_facts() + f"window_rows=2\nnode=a vram_room=9000000000 ram_room=1000000 layer_ms=0.5\n"
                              f"node=b vram_room=9000000000 ram_room={room} layer_ms=0.6 up_mbit=900 down_mbit=900 delay=a:0.2\n")
            mine, stratas = run(EXE, "--plan-split", path), run(PLAN_EXE, "--plan-split", path)
            self.assertEqual((mine.returncode, mine.stdout), (code, stratas.stdout))
            self.assertEqual(stratas.returncode, code)
            self.assertEqual(mine.stderr.partition(": ")[2], stratas.stderr.partition(": ")[2])


if __name__ == "__main__":
    unittest.main()
