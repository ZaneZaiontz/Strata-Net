"""The remote-stage layer-split tuner: measures this PC (the main process: the first layers, the head and the drafter)
and every node (a PC running tools/stage_node.py with a stage worker) once, then recommends the split points and the
prompt chunk, and writes the configs that run them.

    python3 tools/stage_tune.py tune  cluster.json OUTDIR     measure, search, write OUTDIR/{main.json,nodes.json,report.md}
    python3 tools/stage_tune.py apply cluster.json OUTDIR     start the nodes' workers as OUTDIR/nodes.json says
                                                              (then serve OUTDIR/main.json as any config)
    python3 tools/stage_tune.py start cluster.json OUTDIR --layer-split K[,K2...] [--config RUN_CONFIG]
                                                              no tuning: start the nodes' workers for that split and
                                                              write OUTDIR/main.json for it (the main config is
                                                              RUN_CONFIG, else cluster.json's "main"; a node's
                                                              "model" names one in its data folder); prints the
                                                              command that serves it
    python3 tools/stage_tune.py stop  cluster.json OUTDIR     stop the workers `start` started (OUTDIR/nodes.json)
    python3 tools/stage_tune.py check cluster.json OUTDIR     test this PC and every node, and the link of every
                                                              pair of them, in rounds: OUTDIR/check.json
                                                              (tools/pool_check.py)
    python3 tools/stage_tune.py plan  cluster.json FACTS [--facts-only]
                                                              gather the facts for strata --plan-split from the
                                                              agents and run it (needs each PC's "ram_keep_mib" and
                                                              the "plan" block: docs/REMOTE_STAGE.md, "Gathering the
                                                              facts")

cluster.json:
    {
      "main": {"config": "/opt/strata/strata-iq3_s.json",   the model's server config (args, key, sampling)
               "exe": "/opt/strata/build/strata", "cwd": "/opt/strata",
               "python": "/opt/strata/.venv/bin/python", "port": 8080,
               "api_key_file": "/opt/strata/api-key", "extra": []},
      "nodes": [{"name": "node-b", "agent": "https://192.0.2.11:7840", "host": "192.0.2.11", "port": 7841,
                 "ship": false,                      true: send the node its layers first (tools/stage_ship.py); its
                                                     /start then names the shipped model, so node.json need not
                 "cache": "auto",                    or N: an expert cache of N times the model's largest expert
                                                     blob (a desktop's card, a VRAM budget: ~2.2 MiB a slot for
                                                     IQ3_S, ~3 MiB for UD-Q4_K_XL, plus ~1 GiB for the rest)
                 "max_layers": null}],               the most layers it may hold (its RAM: ~1.1 GiB pinned a layer
                                                     for IQ3_S, ~1.5 GiB for UD-Q4_K_XL)
      "ship": {"model_dir": "/data/models/<model>", "pack_dir": "/data/packs/<pack>",
               "profile": "/opt/strata/data/expert-profile.bin", "bin_dir": null},
      "tls_dir": "/opt/strata/stage-tls",   this PC's key folder (strata --stage-keygen; STRATA_STAGE_TLS, when set,
                                            instead): the agents and the first worker check this PC's certificate
      "corpus": "/opt/strata/corpus.txt",
      "goal": {
        "measure_tokens": 32000,      the prompt every searched configuration reads ("prompt_tokens" works too)
        "answer_tokens": 500,
        "profile": [[8000, 0.3], [32000, 0.5], [100000, 0.2]],   the workload: prompt lengths and their weights
        "max_context": 131072,        every process's --max-context (262144: the model's limit); the pick is checked
        "verify_max_context": true,   with one prompt near it
        "top_n": 3                    how many of the searched configurations the profile measures
      },
      "chunks": [4096, 5888, 8192],   the prompt chunks to try (the first one is the safe start)
      "max_runs": 10, "init_splits": null    e.g. [26] or [20, 34]; default: by VRAM
    }

The stages run in the order the nodes are listed: main -> node 1 -> node 2 -> ...; every node but the last is a
relay worker (its rows go on to the next node, the next node's reply comes back through it).

The model: its layer count and every layer's bytes come from the GGUF shards next to the main config's --native
(Qwen3.8-Flash-Next: 48 layers; the UD packs have a few heavier layers), so a split is balanced by bytes.

What it measures, per configuration (every process restarted): a prompt of goal.measure_tokens with a 320-token
answer, then three short prompts with 256-token answers; and from the logs (STRATA_REMOTE_TIMING=1) each stage's own
time per prompt chunk and per decode window.  A request's time is prompt / prefill + answer_tokens / decode.

The search: a first split by VRAM; the split that balances the stages' measured prompt cost per byte; the larger
prompt chunks at the better of the two (a larger chunk costs VRAM the decode cache would use - when the engine says
"add --vram-reserve-mib N" the chunk is tried once more with it); then, at the best chunk, each split point two and
then one layer either way while that wins (the best split moves with the chunk).  Then the goal.top_n best read
every prompt length of goal.profile (the score: the weighted mean request time), and the winner reads one prompt
near goal.max_context (a configuration that does not finish it is passed over for the next).  Measured on a busy PC
the numbers move a few percent between runs: the report lists every run.
"""
from __future__ import annotations

import collections
import hashlib
import http.client
import ipaddress
import itertools
import json
import os
import platform
import re
import socket
import ssl
import statistics
import subprocess
import sys
import time
import types
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pool_check  # noqa: E402
import stage_node  # noqa: E402  (the agents' TLS)

N_LAYERS_DEFAULT = 48      # Qwen3.8-Flash-Next (every variant Strata runs), when the GGUF cannot be read
MIN_LAYERS = 2             # the fewest layers a stage may hold
CHARS_PER_TOKEN = 3.0      # this tokenizer on English prose (bench_ctx.py; real prompts come out ~10% shorter)
LONG_ANSWER = 320
SHORT_PROMPTS = ("Write a Python function that merges two sorted lists into one sorted list, with a docstring and "
                 "two tests.",
                 "Explain in two paragraphs how a refrigerator moves heat from inside to outside.",
                 "List twelve European capitals with one sentence about each.")
SHORT_ANSWER = 256
MODEL_HINT = ("; either name a model in its data folder as its cluster.json entry's \"model\" (the /fetch job's "
              "\"model\" after `stage_fetch.py ... --pack PACK --profile PROFILE`, a separate change), or enter the "
              "three in its node.json by hand")
PROBE_MIB = 1
LINK_TEST_S = 5.0
LINK_TIMEOUT_S = 60


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def arg_value(args: list, flag: str) -> str | None:
    return str(args[args.index(flag) + 1]) if flag in args and args.index(flag) + 1 < len(args) else None


def with_arg(args: list, flag: str, value: str) -> list:
    out = list(args)
    if flag in out:
        out[out.index(flag) + 1] = value
    else:
        out += [flag, value]
    return out


def model_layers(native: str | None) -> tuple[int, list[int]]:
    """The layer count and each layer's tensor bytes, from the GGUF shards next to --native (uniform without)."""
    if not native or not Path(native).exists():
        return N_LAYERS_DEFAULT, [1] * N_LAYERS_DEFAULT
    from gguf_reader import GGUFFile
    by: collections.Counter = collections.Counter()
    blocks = nextn = None
    for p in sorted(Path(native).parent.glob("*.gguf")):
        g = GGUFFile(p)
        for k, v in g.metadata.items():
            if k.endswith(".block_count") and isinstance(v, int):
                blocks = v
            elif k.endswith(".nextn_predict_layers") and isinstance(v, int):
                nextn = v
        for t in g.tensors:
            m = re.match(r"blk\.(\d+)\.", t.name)
            if m:
                by[int(m.group(1))] += t.expected_bytes() or 0
    n = (blocks - (nextn or 0)) if blocks else (max(by) + 1 if by else N_LAYERS_DEFAULT)
    return n, [by.get(i, 0) or 1 for i in range(n)]


# ---------------------------------------------------------------- nodes (tools/stage_node.py)
class Node:
    def __init__(self, spec: dict, ctx: ssl.SSLContext | None):
        self.name = spec.get("name", spec["host"])
        self.id = spec.get("fingerprint", "")[:16]
        self.agent = stage_node.agent_url(spec["agent"])
        self.host = spec["host"]
        self.port = int(spec.get("port", 7841))
        self.cache = spec.get("cache", "auto")
        self.extra = list(spec.get("extra", []))
        self.ship = bool(spec.get("ship", False))
        self.max_layers = int(spec["max_layers"]) if spec.get("max_layers") else None
        self.ctx = ctx
        self.opener = stage_node.https_opener(ctx) if ctx is not None else None
        self.info: dict = {}

    @property
    def stage_addr(self) -> str:
        return f"{self.host}:{self.port}"

    @property
    def stage_agent(self) -> str:
        """The agent at the stage link's address (the same port): reachable there when node.json's agent_bind is."""
        u = urllib.parse.urlparse(self.agent)
        return f"{u.scheme}://{self.host}:{u.port or 7840}"

    def call(self, path: str, body: dict | None = None, timeout: float = 900, data: bytes | None = None,
             base: str | None = None) -> dict:
        headers = {}
        if data is None and body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        url = (base or self.agent) + path
        req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
        try:
            with self.opener.open(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            return {"ok": False, "error": f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"}
        except (urllib.error.URLError, OSError) as e:
            return {"ok": False, "error": f"{base or self.agent}: {e}"}

    def log(self, lines: int = 4000) -> list[str]:
        return self.call(f"/log?port={self.port}&lines={lines}").get("log", [])

    def fetch(self, path: str, base: str) -> bytes:
        with self.opener.open(base + path, timeout=LINK_TIMEOUT_S) as r:
            return r.read()


def timed_mb_s(mib: int, fn) -> float | None:
    """`mib` MiB over the seconds `fn` took (MB/s), None when it failed or answered false."""
    t0 = time.perf_counter()
    try:
        ok = fn()
    except (urllib.error.URLError, OSError):
        return None
    return (mib << 20) / (time.perf_counter() - t0) / 1e6 if ok else None


def link_mib(mb_s: float) -> int:
    """The MiB a link test sends to take about LINK_TEST_S at `mb_s`, from 1 to 64."""
    return max(1, min(64, int(mb_s * LINK_TEST_S * 1e6) >> 20))


def sized(test, mib: int | None) -> float | None:
    """test(MiB) -> MB/s, run with `mib`, else with PROBE_MIB and then with the size that takes about LINK_TEST_S at
    the probe's speed, once more sized from that when it took under half of LINK_TEST_S (a probe reads low on a link
    with a long round trip).  A run that fails (a timeout after a burst) leaves the last good measurement."""
    if mib:
        return test(mib)
    last = test(PROBE_MIB)
    m = link_mib(last or 0)
    for _ in range(2):
        got = test(m)
        if not got:
            return last
        last, took, m_next = got, (m << 20) / got / 1e6, link_mib(got)
        if took >= LINK_TEST_S / 2 or m_next == m:
            return last
        m = m_next
    return last


def measure_links(nodes: list[Node], mib: int | None = None, pings: int = 20) -> list[dict]:
    """main -> node 1 -> node 2 ...: each hop's throughput both ways (through the agents' /sink, /source and /send:
    `mib` MiB, else sized to the link) and `pings` round trips, on the stage link's address when the agent answers
    there (node.json agent_bind), else on the agent's own.  Per hop "up_mb_s" from the earlier PC, "down_mb_s" back
    to it and "rtt_ms"; None for what an agent older than this tool cannot measure."""
    say("links:")
    hops, prev, prev_base = [], None, None

    def send(frm: Node, url: str, m: int) -> float | None:
        return frm.call("/send", {"url": url, "mib": m}, timeout=LINK_TIMEOUT_S).get("mb_s")

    for n in nodes:
        on_stage = n.stage_agent == n.agent or n.call("/ping", timeout=5, base=n.stage_agent).get("ok")
        base = n.stage_agent if on_stage else n.agent
        if prev is None:
            up = sized(lambda m: timed_mb_s(m, lambda: n.call("/sink", data=bytes(m << 20), timeout=LINK_TIMEOUT_S,
                                                              base=base).get("ok")), mib)
            down = sized(lambda m: timed_mb_s(m, lambda: len(n.fetch(f"/source?mib={m}", base)) == m << 20), mib)
            rtt = stage_node.ping_ms(base, n.ctx, pings)
            frm = "main"
        else:
            up = sized(lambda m: send(prev, base, m), mib)
            rtt = prev.call("/send", {"url": base, "mib": PROBE_MIB, "pings": pings},
                            timeout=LINK_TIMEOUT_S).get("ping_ms")
            down = sized(lambda m: send(n, prev_base, m), mib)
            frm = prev.name
        where = "the stage link" if on_stage else (
            f"the agent's address - the stage link to {n.host} is not measured (node.json agent_bind)")
        trip = f"round trip {min(rtt):.1f} ms, 90% under {stage_node.p90(rtt):.1f}" if rtt else \
            "no round trip (an older agent)"
        say(f"  {frm} -> {n.name}: {up or 0:.0f} MB/s, back {down or 0:.0f} MB/s, {trip} ({where})")
        hops.append({"from": frm, "to": n.name, "up_mb_s": up, "down_mb_s": down, "rtt_ms": rtt})
        prev, prev_base = n, base
    return hops


# ---------------------------------------------------------------- the main process (serve/server.py)
class Main:
    def __init__(self, spec: dict, tls: Path, outdir: Path):
        self.spec = spec
        self.tls = tls   # this PC's key folder: the main process links to the first worker with it
        self.outdir = outdir
        self.base = json.loads(Path(spec["config"]).read_text(encoding="utf-8"))
        self.port = int(spec.get("port", 8080))
        kf = spec.get("api_key_file")
        self.key = Path(kf).read_text().strip() if kf and Path(kf).exists() else os.environ.get("STRATA_API_KEY", "")
        self.proc: subprocess.Popen | None = None
        self.log_path = outdir / "main-engine.log"

    def config(self, splits: list[int], chunk: int, first: Node, timing: bool, max_context: int, extra=()) -> dict:
        args = list(self.base["args"])
        if "--conversation-cache-mib" in args:   # parking (docs/remote-stage/PARKING.md) is not what is tuned: off
            i = args.index("--conversation-cache-mib")
            del args[i:i + 2]
        args = with_arg(args, "--prefill", str(chunk))
        args = with_arg(args, "--max-context", str(max_context))
        args += ["--layer-split", str(splits[0]), "--split-device", "0", "--remote-stage", first.stage_addr]
        args += [str(a) for a in self.spec.get("extra", [])] + [str(a) for a in extra]
        cfg = dict(self.base)
        env = dict(cfg.get("env") or {})
        env.pop("STRATA_STAGE_TOKEN", None)
        env["STRATA_STAGE_TLS"] = str(self.tls)
        if timing:
            env["STRATA_REMOTE_TIMING"] = "1"
        cfg.update(exe=self.spec.get("exe", cfg.get("exe")), cwd=self.spec.get("cwd", cfg.get("cwd")), args=args,
                   env=env,
                   log=str(self.log_path), model_name=self.base.get("model_name", "strata") + "-stages")
        return cfg

    def start(self, cfg: dict) -> tuple[bool, str]:
        self.stop()
        path = self.outdir / "main-run.json"
        path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        if self.log_path.exists():
            self.log_path.unlink()
        out = open(self.outdir / "main-server.out", "wb")
        self.proc = subprocess.Popen([self.spec["python"], "serve/server.py", "--engine", "strata", "--config",
                                      str(path), "--port", str(self.port)], cwd=self.spec["cwd"],
                                     stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        out.close()
        t0 = time.time()
        while time.time() - t0 < 900:
            time.sleep(3)
            if self.proc.poll() is not None:
                return False, tail(self.outdir / "main-server.out", 30)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=3) as r:
                    h = json.load(r)
                if h.get("loaded"):
                    return True, ""
            except (urllib.error.URLError, OSError, ValueError):
                pass
            if self.log_path.exists():   # an engine that exited reports it in the server's output
                srv = (self.outdir / "main-server.out").read_text(encoding="utf-8", errors="replace")
                if "stopped unexpectedly" in srv or "engine exited" in srv:
                    return False, tail(self.outdir / "main-server.out", 30)
        return False, "not loaded after 900 s"

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(120)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(30)
        self.proc = None
        exe = self.spec["exe"]
        for _ in range(120):   # the engine (the server's child) frees the GPU before the next start
            if subprocess.run(["pgrep", "-f", exe], capture_output=True).returncode != 0:
                break
            time.sleep(1)

    def chat(self, content: str, max_tokens: int) -> dict:
        body = {"model": "strata", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
                "reasoning_effort": "none", "temperature": 0.0}
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", json.dumps(body).encode(),
                                     headers)
        try:
            with urllib.request.urlopen(req, timeout=7200) as r:
                resp = json.load(r)
        except urllib.error.HTTPError as e:
            return {"error": e.read().decode(errors="replace")[:300]}
        except (urllib.error.URLError, OSError) as e:
            return {"error": str(e)}
        tm = resp.get("timings") or {}
        return {"prompt_n": tm.get("prompt_n"), "prefill_tps": tm.get("prompt_per_second"),
                "gen_n": tm.get("predicted_n"), "decode_tps": tm.get("predicted_per_second"),
                "text": (resp["choices"][0]["message"].get("content") or "")[:120]}


def tail(path: Path, n: int) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except OSError:
        return ""


# ---------------------------------------------------------------- logs -> per-stage times
RE_PF_OWN = re.compile(r"strata prefill: layers (\d+)-(\d+), chunk T=(\d+) at (\d+): own (\d+) ms")
RE_WK_CHUNK = re.compile(r"strata stage worker: chunk T=(\d+) at (\d+): read in (\d+) ms")
RE_WK_WIN = re.compile(r"strata stage worker: windows: own layers ([\d.]+) ms")
RE_MAIN_WIN = re.compile(r"strata remote: main process between windows ([\d.]+) ms")
RE_VRAM = re.compile(r"(\d+) MiB of VRAM free with everything loaded")
RE_RESERVE = re.compile(r"add --vram-reserve-mib (\d+)")


def median_or_none(xs: list[float]) -> float | None:
    return statistics.median(xs) if xs else None


def stage_times(lines: list[str], chunk: int, last: bool) -> dict:
    """A stage's own prompt-chunk time (full chunks only) and decode-window time from its log."""
    pf = [float(m.group(5)) for m in map(RE_PF_OWN.search, lines) if m and int(m.group(3)) == chunk]
    if last or not pf:   # the last worker reports the chunk it read (a relay its sending stage's line)
        pf = pf or [float(m.group(3)) for m in map(RE_WK_CHUNK.search, lines) if m and int(m.group(1)) == chunk]
    win = [float(m.group(1)) for m in map(RE_WK_WIN.search, lines) if m]
    win = win or [float(m.group(1)) for m in map(RE_MAIN_WIN.search, lines) if m]
    vram = [int(m.group(1)) for m in map(RE_VRAM.search, lines) if m]
    return {"pf_chunk_ms": median_or_none(pf), "window_ms": median_or_none(win[1:] or win),
            "vram_free_mib": vram[-1] if vram else None}


# ---------------------------------------------------------------- the tuner
class Tuner:
    def __init__(self, cluster: dict, outdir: Path):
        self.cl = cluster
        self.outdir = outdir
        outdir.mkdir(parents=True, exist_ok=True)
        if cluster.get("token_file"):
            sys.stderr.write("stage_tune: cluster.json's token_file is not used any more (tls_dir instead)\n")
        tls = stage_node.tls_dir(cluster.get("tls_dir"), "stage_tune")
        self.ctx = stage_node.client_context(tls, "stage_tune")
        self.nodes = [Node(n, self.ctx) for n in cluster["nodes"]]
        self.main = Main(cluster["main"], tls, outdir)
        self.n_layers, self.layer_bytes = model_layers(arg_value(self.main.base["args"], "--native"))
        self.pre = [0] + list(itertools.accumulate(self.layer_bytes))
        goal = cluster.get("goal", {})
        self.measure_tokens = int(goal.get("measure_tokens", goal.get("prompt_tokens", 32000)))
        self.answer_tokens = int(goal.get("answer_tokens", 500))
        self.profile = [(int(n), float(w)) for n, w in goal.get("profile", [])]
        base_ctx = arg_value(self.main.base["args"], "--max-context")
        self.max_context = int(goal.get("max_context") or base_ctx or 131072)
        self.verify_max = bool(goal.get("verify_max_context", True))
        self.top_n = int(goal.get("top_n", 3))
        self.ship_cfg = cluster.get("ship") or {}
        ml = cluster["main"].get("max_layers")
        self.max_layers = [int(ml) if ml else None] + [n.max_layers for n in self.nodes]   # per stage
        self.corpus = Path(cluster["corpus"]).read_text(encoding="utf-8", errors="replace")
        self.cpt = CHARS_PER_TOKEN   # chars per token of this corpus, learned from the prompts read
        self.runs: list[dict] = []
        self.runs_path = outdir / "runs.jsonl"
        self.clock_notes: dict[str, str] = {}   # node -> its agent's "NOT locked" answer (gpu_clocks failed)

    def stages(self, splits: list[int]) -> list[tuple[int, int]]:
        b = [0] + list(splits) + [self.n_layers]
        return [(b[i], b[i + 1]) for i in range(len(b) - 1)]

    def node_extra(self, n: Node) -> list:
        return [str(a) for a in n.extra] + ["--max-context", str(self.max_context)]

    def ship_layers(self, n: Node, lo: int, hi: int) -> tuple[bool, str]:
        """Send the node what layers lo..hi-1 need and it lacks (tools/stage_ship.py)."""
        import stage_ship
        c = self.ship_cfg
        if not c.get("model_dir"):
            return False, "a node with \"ship\": true needs cluster.json's \"ship\" paths"
        items = stage_ship.plan(Path(c["model_dir"]), Path(c["pack_dir"]), Path(c["profile"]),
                                Path(c["bin_dir"]) if c.get("bin_dir") else None, lo, hi)
        try:
            stage_ship.ship(stage_ship.Agent(n.agent, self.ctx), items, say=lambda m: say("  " + m))
        except (SystemExit, OSError, urllib.error.URLError) as e:
            return False, f"shipping layers {lo}-{hi - 1}: {e}"
        return True, ""

    def start_req(self, i: int, lo: int, hi: int, chunk: int) -> dict:
        """Node i's /start for layers lo..hi-1."""
        n = self.nodes[i]
        req = {"begin": lo, "port": n.port, "prefill": chunk, "cache": n.cache, "extra": self.node_extra(n)}
        if n.ship:   # the model shipped to the node's data_dir: its node.json need not name one
            c = self.ship_cfg
            req["model"] = {"dir": Path(c["model_dir"]).name, "pack": Path(c["pack_dir"]).name,
                            "native": Path(arg_value(self.main.base["args"], "--native")).name,
                            "profile": Path(c["profile"]).name}
        if i + 1 < len(self.nodes):
            req.update(end=hi, next=self.nodes[i + 1].stage_addr)
        return req

    def node_notes(self) -> list[str]:
        """What the nodes' /info and their /start answers say the user should change."""
        notes = [f"{name}: its gpu_clocks were not applied ({why}); the measurements ran with the driver's clocks"
                 for name, why in self.clock_notes.items()]
        for n in self.nodes:
            system = str(n.info.get("system", ""))
            if (system.startswith("Windows") or "microsoft" in system.lower()) and not n.info.get("gpu_clocks"):
                notes.append(f"{n.name} runs under Windows (WDDM, WSL included): its driver lowers the GPU's clocks "
                             "between decode windows. Lock them while the worker runs - node.json \"gpu_clocks\" "
                             "with the agent run as administrator (an RTX 3070: 12-22 ms a window unlocked, 3.7-4.1 "
                             "ms locked; docs/REMOTE_STAGE.md). Under WSL lock them from Windows (nvidia-smi -lgc/-lmc).")
        return notes

    def start_nodes(self, splits: list[int], chunk: int) -> tuple[bool, str]:
        for n in self.nodes:
            n.call("/stop", {})
        ranges = self.stages(splits)[1:]
        for i in reversed(range(len(self.nodes))):   # the last first: a relay connects to the next when it starts
            n, (lo, hi) = self.nodes[i], ranges[i]
            if n.ship:
                ok, why = self.ship_layers(n, lo, hi)
                if not ok:
                    return False, f"{n.name}: {why}"
            r = n.call("/start", self.start_req(i, lo, hi, chunk))
            if not r.get("ok"):
                return False, f"{n.name}: " + (r.get("error") or "") + "\n" + "\n".join(r.get("log", [])[-15:])
            say(f"  {n.name}: layers {lo}-{hi - 1} up in {r.get('seconds')} s"
                + (f"; clocks: {r['clocks']}" if r.get("clocks") else ""))
            if "NOT locked" in str(r.get("clocks", "")):
                self.clock_notes[n.name] = r["clocks"]
            elif r.get("clocks"):
                self.clock_notes.pop(n.name, None)   # locked this time (the agent restarted as administrator)
        return True, ""

    def prompt(self, tokens: int, salt: int) -> str:
        n = int(tokens * self.cpt)
        text = self.corpus * (1 + (n + salt) // max(1, len(self.corpus)))
        start = salt % max(1, len(self.corpus))   # a different slice per length
        return ("Here is a long document. After reading it, write a detailed technical summary of its main ideas in "
                "about 250 words.\n\n<document>\n" + text[start:start + n] + "\n</document>")

    def score(self, by_ctx: dict, weights: list[tuple[int, float]]) -> float | None:
        tot = wsum = 0.0
        for n, w in weights:
            r = by_ctx.get(str(n))
            if not r or not r.get("prefill_tps") or not r.get("decode_tps"):
                return None
            tot += w * ((r["prompt_n"] or n) / r["prefill_tps"] + self.answer_tokens / r["decode_tps"])
            wsum += w
        return tot / wsum if wsum else None

    def measure(self, splits: list[int], chunk: int, extra=(), contexts=None, kind: str = "search") -> dict:
        contexts = list(contexts or [self.measure_tokens])
        key = [list(splits), chunk, list(extra), kind, contexts]
        for r in self.runs:   # measured already
            if r["key"] == key:
                return r
        say(f"measure ({kind}): splits {splits} (stages {self.stages(splits)}), chunk {chunk} {' '.join(extra)}"
            + (f", prompts {contexts}" if kind != "search" else ""))
        run = {"key": key, "kind": kind, "splits": list(splits), "chunk": chunk, "extra": list(extra),
               "contexts": contexts, "stages": self.stages(splits), "ok": False, "by_ctx": {}}
        ok, why = self.start_nodes(splits, chunk)
        if ok:
            ok, why = self.main.start(self.main.config(splits, chunk, self.nodes[0], True, self.max_context, extra))
        if not ok:
            run["error"] = why.strip()[-1500:]
            if self.main.log_path.exists():   # an engine that ran out of VRAM says how much headroom it wants
                res = [int(m.group(1)) for m in map(RE_RESERVE.search, self.main.log_path.read_text(
                    encoding="utf-8", errors="replace").splitlines()) if m]
                if res:
                    run["suggested_reserve_mib"] = res[-1]
            self.main.stop()
            say(f"  does not run: {why.strip().splitlines()[-1] if why.strip() else '?'}")
            self.record(run)
            return run
        failed = None
        for i, n in enumerate(contexts):
            text = self.prompt(n, 7919 * (i + 1))
            r = self.main.chat(text, LONG_ANSWER)
            run["by_ctx"][str(n)] = r
            if r.get("error") or not r.get("prefill_tps") or not r.get("decode_tps"):
                failed = r.get("error", "no prefill or decode timing")
                break
            if r.get("prompt_n"):   # the corpus's real chars per token (code or CJK read denser than prose)
                self.cpt = len(text) / r["prompt_n"]
        if failed is None and kind != "max":
            shorts = [self.main.chat(p, SHORT_ANSWER) for p in SHORT_PROMPTS]
            run["short_decode"] = median_or_none([s["decode_tps"] for s in shorts if s.get("decode_tps")])
        main_lines = self.main.log_path.read_text(encoding="utf-8", errors="replace").splitlines() \
            if self.main.log_path.exists() else []
        st = [stage_times(main_lines, chunk, last=False)]
        for i, nd in enumerate(self.nodes):
            st.append(stage_times(nd.log(), chunk, last=i + 1 == len(self.nodes)))
        for s, (lo, hi) in zip(st, run["stages"]):
            s["layers"] = hi - lo
            s["bytes"] = self.pre[hi] - self.pre[lo]
        run["per_stage"] = st
        res = [int(m.group(1)) for m in map(RE_RESERVE.search, main_lines) if m]
        if res:
            run["suggested_reserve_mib"] = res[-1]
        if failed is not None:
            run["error"] = failed
            say(f"  failed: {failed[:200]}")
        else:
            run["ok"] = True
            first = run["by_ctx"][str(contexts[0])]
            run["prefill_tps"], run["decode_tps"] = first["prefill_tps"], first["decode_tps"]
            weights = self.profile if kind == "profile" else [(n, 1.0) for n in contexts]
            run["request_s"] = self.score(run["by_ctx"], weights)
            say(f"  " + "; ".join(f"{n // 1000}K: prefill {run['by_ctx'][str(n)]['prefill_tps']:.0f}, decode "
                                  f"{run['by_ctx'][str(n)]['decode_tps']:.1f}" for n in contexts)
                + (f" (short {run['short_decode']:.1f})" if run.get("short_decode") else "")
                + f", request {run['request_s']:.1f} s; stages: "
                + ", ".join(f"{s['layers']}L pf {s['pf_chunk_ms'] or 0:.0f} ms win {s['window_ms'] or 0:.1f} ms"
                            for s in st))
        self.main.stop()
        self.record(run)
        return run

    def record(self, run: dict) -> None:
        self.runs.append(run)
        with open(self.runs_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(run) + "\n")

    # ------------------------------------------------------------ the search
    def split_by_cost(self, rate: list[float]) -> list[int]:
        """The split points that make the slowest stage fastest, stage s costing rate[s] per byte of its layers
        (every split of the layers into len(rate) runs of at least MIN_LAYERS is tried)."""
        n, S = self.n_layers, len(rate)
        best = None
        for sp in itertools.combinations(range(MIN_LAYERS, n - MIN_LAYERS + 1), S - 1):
            b = (0,) + sp + (n,)
            if not self.valid(list(sp)):
                continue
            cost = max((self.pre[b[i + 1]] - self.pre[b[i]]) * rate[i] for i in range(S))
            if best is None or cost < best[0]:
                best = (cost, list(sp))
        if best is None:
            sys.exit("stage_tune: no split fits every stage's max_layers")
        return best[1]

    def initial_splits(self) -> list[int]:
        if self.cl.get("init_splits"):
            return [int(x) for x in self.cl["init_splits"]]
        # by VRAM: each stage's share of the bytes follows its card's free memory (the main process keeps ~1.5 GB
        # for the head, the drafter and the windows)
        vram = [self.main_vram_mib() - 1500]
        for n in self.nodes:
            g = (n.info.get("gpus") or [{}])[0]
            vram.append(max(1000, g.get("free_mib", g.get("vram_mib", 8000)) - 500))
        return self.split_by_cost([1.0 / v for v in vram])

    def main_vram_mib(self) -> int:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=20).stdout
            return int(out.split()[0])
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            return 10000

    def balanced(self, run: dict) -> list[int] | None:
        """The split that gives every stage the same prompt time, from the run's cost per byte of each stage."""
        rate = []
        for s in run.get("per_stage", []):
            if not s.get("pf_chunk_ms") or not s.get("bytes"):
                return None
            rate.append(s["pf_chunk_ms"] / s["bytes"])
        return self.split_by_cost(rate)

    def valid(self, splits: list[int]) -> bool:
        b = [0] + splits + [self.n_layers]
        caps = getattr(self, "max_layers", None) or [None] * (len(b) - 1)
        return all(b[i + 1] - b[i] >= MIN_LAYERS and (caps[i] is None or b[i + 1] - b[i] <= caps[i])
                   for i in range(len(b) - 1))

    def best(self, chunk: int | None = None, kind: str = "search") -> dict | None:
        ok = [r for r in self.runs if r["ok"] and r["kind"] == kind and (chunk is None or r["chunk"] == chunk)]
        return min(ok, key=lambda r: r["request_s"]) if ok else None

    def search(self) -> dict | None:
        max_runs = int(self.cl.get("max_runs", 10))
        chunks = [int(c) for c in self.cl.get("chunks", [4096, 5888, 8192])]
        c0 = chunks[0]
        r = self.measure(self.initial_splits(), c0)
        if not r["ok"]:
            say("the first split does not run; trying an even one")
            r = self.measure(self.split_by_cost([1.0] * (len(self.nodes) + 1)), c0)
            if not r["ok"]:
                return None
        # 1. balance the stages' prompt time
        bal = self.balanced(r)
        if bal and bal != r["splits"] and self.valid(bal):
            self.measure(bal, c0)
        # 2. the prompt chunk, at the best split so far
        splits = self.best(c0)["splits"]
        for c in chunks[1:]:
            r = self.measure(splits, c)
            if not r["ok"] and r.get("suggested_reserve_mib"):
                extra = ["--vram-reserve-mib", str(r["suggested_reserve_mib"] + 100)]
                say(f"  the engine asks for more VRAM headroom: once more with {' '.join(extra)}")
                r = self.measure(splits, c, extra)
            if not r["ok"]:
                say(f"  chunk {c} does not run at this split; larger ones are not tried")
                break
        best = self.best()
        chunk, extra = best["chunk"], best["extra"]
        # 3. the split points at that chunk: two, then one layer either way, while that wins
        for step in (2, 1):
            improved = True
            while improved and len(self.runs) < max_runs:
                improved = False
                cur = min((x for x in self.runs if x["ok"] and x["kind"] == "search" and x["chunk"] == chunk
                           and x["extra"] == extra), key=lambda x: x["request_s"])
                for i in range(len(cur["splits"])):
                    for d in (-step, step):
                        cand = list(cur["splits"])
                        cand[i] += d
                        if not self.valid(cand) or len(self.runs) >= max_runs:
                            continue
                        r = self.measure(cand, chunk, extra)
                        if r["ok"] and r["request_s"] < cur["request_s"]:
                            improved = True
                            break
                    if improved:
                        break
        return self.best()

    def tune(self) -> dict | None:
        say(f"model: {self.n_layers} layers, {self.pre[-1] / 2**30:.1f} GiB of layer tensors "
            f"({min(self.layer_bytes) / 2**30:.2f}-{max(self.layer_bytes) / 2**30:.2f} GiB a layer); goal: "
            f"{self.measure_tokens}-token prompts searched, profile {self.profile or 'none'}, max context "
            f"{self.max_context}")
        say("nodes:")
        for n in self.nodes:
            n.info = n.call("/info", timeout=30)
            if not n.info.get("ok"):
                sys.exit(f"stage_tune: {n.name} ({n.agent}) does not answer: {n.info.get('error')}")
            g = (n.info.get("gpus") or [{}])[0]
            say(f"  {n.name}: {g.get('name')} {g.get('vram_mib')} MiB ({g.get('free_mib')} free), PCIe gen "
                f"{g.get('pcie_gen')} x{g.get('pcie_width')}, RAM {n.info.get('ram', {}).get('total_mib')} MiB, "
                f"{n.info.get('cpus')} CPUs")
        for x in self.node_notes():
            say("  note: " + x)
        measure_links(self.nodes)
        if self.search() is None:
            return None
        # the best few over the whole workload profile
        seen, cands = set(), []
        for r in sorted((x for x in self.runs if x["ok"] and x["kind"] == "search"), key=lambda x: x["request_s"]):
            k = (tuple(r["splits"]), r["chunk"], tuple(r["extra"]))
            if k not in seen:
                seen.add(k)
                cands.append(r)
        cands = cands[:self.top_n]
        if self.profile and [n for n, _ in self.profile] != [self.measure_tokens]:
            ranked = []
            for c in cands:
                p = self.measure(c["splits"], c["chunk"], c["extra"], [n for n, _ in self.profile], "profile")
                if p["ok"]:
                    ranked.append(p)
            ranked.sort(key=lambda x: x["request_s"])
        else:
            ranked = cands
        if not ranked:
            return None
        if not self.verify_max:
            return ranked[0]
        # the pick must read a prompt near the largest context it is configured for
        near = int(self.max_context * 0.95) - LONG_ANSWER
        for r in ranked:
            v = self.measure(r["splits"], r["chunk"], r["extra"], [near], "max")
            if v["ok"]:
                r["max_check"] = v["by_ctx"][str(near)]
                return r
            say(f"  does not read a {near}-token prompt: the next one")
        return None

    def write(self, best: dict) -> None:
        main_cfg = self.main.config(best["splits"], best["chunk"], self.nodes[0], False, self.max_context,
                                    best["extra"])
        (self.outdir / "main.json").write_text(json.dumps(main_cfg, indent=1), encoding="utf-8")
        ranges = self.stages(best["splits"])[1:]
        nodes = []
        for i, (n, (lo, hi)) in enumerate(zip(self.nodes, ranges)):
            nodes.append({"name": n.name, "agent": n.agent, **self.start_req(i, lo, hi, best["chunk"])})
        (self.outdir / "nodes.json").write_text(json.dumps(nodes, indent=1), encoding="utf-8")
        st = lambda r: " ".join(f"{a}-{b - 1}" for a, b in r["stages"])   # noqa: E731
        lines = ["# Layer-split tuning", "",
                 f"Model: {self.n_layers} layers, {self.pre[-1] / 2**30:.1f} GiB of layer tensors. Max context "
                 f"{self.max_context}. Searched with {self.measure_tokens}-token prompts and "
                 f"{self.answer_tokens}-token answers (score: a request's seconds).", "",
                 "## Search", "",
                 "| stages (layers) | chunk | prefill tok/s | decode tok/s | short decode | request s | per stage: "
                 "prompt chunk ms / window ms |", "|---|---|---|---|---|---|---|"]
        for r in (x for x in self.runs if x["kind"] == "search"):
            if not r["ok"]:
                lines.append(f"| {st(r)} | {r['chunk']} {' '.join(r['extra'])} | - | - | - | does not run | |")
                continue
            per = "; ".join(f"{s['pf_chunk_ms'] or 0:.0f} / {s['window_ms'] or 0:.1f}" for s in r["per_stage"])
            lines.append(f"| {st(r)} | {r['chunk']} {' '.join(r['extra'])} | {r['prefill_tps']:.0f} | "
                         f"{r['decode_tps']:.1f} | {r.get('short_decode') or 0:.1f} | {r['request_s']:.1f} | {per} |")
        prof = [x for x in self.runs if x["kind"] == "profile"]
        if prof:
            ctxs = [n for n, _ in self.profile]
            lines += ["", f"## Workload profile {self.profile}", "",
                      "| stages | chunk | " + " | ".join(f"{n // 1000}K prefill / decode" for n in ctxs)
                      + " | weighted request s |", "|---" * (len(ctxs) + 3) + "|"]
            for r in prof:
                cells = [f"{r['by_ctx'][str(n)]['prefill_tps']:.0f} / {r['by_ctx'][str(n)]['decode_tps']:.1f}"
                         if str(n) in r["by_ctx"] and r["by_ctx"][str(n)].get("prefill_tps") else "-" for n in ctxs]
                lines.append(f"| {st(r)} | {r['chunk']} | " + " | ".join(cells) + " | "
                             + (f"{r['request_s']:.1f} |" if r["ok"] else "does not run |"))
        mx = [x for x in self.runs if x["kind"] == "max"]
        if mx:
            lines += ["", f"## Near the max context ({self.max_context})", ""]
            for r in mx:
                c = next(iter(r["by_ctx"].values()), {})
                lines.append(f"- {st(r)}, chunk {r['chunk']}: " + (
                    f"{c.get('prompt_n')} tokens read at {c.get('prefill_tps'):.0f} tok/s, decode "
                    f"{c.get('decode_tps'):.1f}" if r["ok"] else f"does not run ({(r.get('error') or '')[:120]})"))
        notes = self.node_notes()
        if notes:
            lines += ["", "## Notes", ""] + [f"- {x}" for x in notes]
        lines += ["", f"**Pick**: stages {st(best)}, chunk {best['chunk']} {' '.join(best['extra'])}", "",
                  "Run it: `python3 tools/stage_tune.py apply cluster.json OUTDIR` starts the workers, then serve "
                  "`OUTDIR/main.json` (serve/server.py --config).", ""]
        (self.outdir / "report.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- split facts for `strata --plan-split`
def layer_ms(gpu: dict) -> float:
    """GPU time per layer per decode window by the engine's layer-split formula (generate.cpp: 0.33 ms on 84 SMs at
    2.617 GHz, the less the more SMs x clock), with the highest clock nvidia-smi allows the card.  The engine takes
    CUDA's clock rate, the lower boost clock, which put the estimate further from the measured speed."""
    return round(0.33 * 84.0 * 2.617 / max(1.0, gpu["sms"] * gpu["max_clock_mhz"] / 1e3), 4)


def qsa_interval(native: str) -> int:
    """Every how many layers one is full attention, from the GGUF's full_attention_interval (the engine's 4 when it
    has none)."""
    from gguf_reader import GGUFFile
    meta = GGUFFile(Path(native)).metadata
    return next((v for k, v in meta.items() if k.endswith(".full_attention_interval") and isinstance(v, int)), 4)


def model_facts(args: list) -> dict:
    """The model facts the main config's files give: the layers, each layer's cache slot (its expert blob, rounded
    up to 256 bytes as the engine does) and its experts' arena from the pack's native_experts.txt, the expert
    profile, the prompt chunk (a numeric --prefill), and with --kv-resident the layers whose K/V a node keeps a pinned
    copy of (the full-attention ones)."""
    pack = arg_value(args, "--pack")
    if not pack:
        sys.exit("stage_tune: the main config names no --pack (the planner reads the experts' sizes from it)")
    lines = (Path(pack) / "native_experts.txt").read_text(encoding="utf-8").splitlines()
    n_expert = int(re.search(r"n_expert (\d+)", lines[0]).group(1))
    blobs = [int(x.split()[4]) for x in lines[1:] if x.strip() and not x.startswith("#")]
    f = {"layers": len(blobs), "experts": n_expert}
    if arg_value(args, "--expert-profile"):
        f["profile"] = arg_value(args, "--expert-profile")
    if (arg_value(args, "--prefill") or "").isdigit():
        f["prompt_chunk"] = int(arg_value(args, "--prefill"))
    f["slot_bytes"] = ",".join(str((b + 255) // 256 * 256) for b in blobs)
    f["layer_arena_bytes"] = ",".join(str(b * n_expert) for b in blobs)
    if "--kv-resident" in args:
        i = qsa_interval(arg_value(args, "--native"))
        f["layer_kv"] = ",".join("1" if layer % i == i - 1 else "0" for layer in range(len(blobs)))
    return f


def row_facts(env: dict, given: dict | None = None) -> dict:
    """The row sizes of the streams the main's env sends as bf16, read as the engine reads STRATA_REMOTE_ROWS and its
    per-stream overrides (unset: only the prompt rows coming back): half the fp32 size, the one `given` (cluster.json's
    "facts") has for row_bytes or prompt_row_bytes, else the planner's."""
    given = given or {}
    f = {}
    for key, stream, base, fp32, default in (("row_bytes", "WINDOW", "row_bytes", 51216, "fp32"),
                                             ("prompt_row_bytes", "PROMPT", "prompt_row_bytes", 40960, "fp32"),
                                             ("drafter_row_bytes", "DRAFT", "prompt_row_bytes", 40960, "bf16")):
        if (env.get("STRATA_REMOTE_ROWS_" + stream) or env.get("STRATA_REMOTE_ROWS") or default) == "bf16":
            f[key] = int(given.get(base, fp32)) // 2
    return f


def pc_facts(name: str, info: dict, spec: dict, keep: str | None = None) -> dict:
    """A PC's own facts from its /info (this PC's read here) and its cluster.json entry: the free VRAM of CUDA's first
    GPU and the available RAM while no worker ran, less the entry's vram_keep_mib (or `keep`, the engine's default,
    said when used) and ram_keep_mib, and the GPU's layer_ms (unless the entry's "facts" give one)."""
    if keep and "vram_keep_mib" not in spec:
        say(f"{name}: no vram_keep_mib given, so the engine's default of {keep} MiB is used; it is high, so the "
            "estimate is pessimistic")
        spec = {**spec, "vram_keep_mib": int(keep)}
    missing = [k for k in ("vram_keep_mib", "ram_keep_mib") if k not in spec]
    if missing:
        sys.exit(f"stage_tune: {name}: cluster.json gives no {' or '.join(missing)}")
    gpus, idle = info.get("gpus") or [], info.get("idle")
    gpu = next((g for g in gpus if g.get("cuda") == 0 and g.get("max_clock_mhz")), None)
    if not idle or gpu is None:
        sys.exit(f"stage_tune: {name}'s agent reports no " + ("idle memory" if not idle else "CUDA GPU speed")
                 + " (an agent older than this tool, or no NVIDIA driver): update it")
    f = {"vram_room": int((idle["free_mib"][gpus.index(gpu)] - spec["vram_keep_mib"]) * 2**20),
         "ram_room": int((idle["available_mib"] - spec["ram_keep_mib"]) * 2**20)}
    if "layer_ms" not in spec.get("facts", {}):
        f["layer_ms"] = layer_ms(gpu)
    return f


def link_facts(hops: list[dict]) -> dict[str, dict]:
    """Each PC's link facts from the measured hops: its upload and download in Mbit/s, the best it reached toward a
    neighbour (the planner prices a crossing at the slower of the sender's upload and the receiver's download), and
    the one-way delay to its next PC, half the median of their round trips."""
    f: dict[str, dict] = collections.defaultdict(dict)
    for h in hops:
        missing = [k for k in ("up_mb_s", "down_mb_s", "rtt_ms") if not h.get(k)]
        if missing:
            sys.exit(f"stage_tune: {h['from']} -> {h['to']}: no {', '.join(missing)} measured (no answer, or "
                     "an agent older than this tool: update it)")
        for pc, key, mb_s in ((h["from"], "up_mbit", h["up_mb_s"]), (h["to"], "down_mbit", h["up_mb_s"]),
                              (h["to"], "up_mbit", h["down_mb_s"]), (h["from"], "down_mbit", h["down_mb_s"])):
            f[pc][key] = max(f[pc].get(key, 0), round(mb_s * 8))
        f[h["from"]]["delay"] = f"{h['to']}:{statistics.median(h['rtt_ms']) / 2:.2f}"
    return f


def engine_facts(exe: str, cfg: dict, known: set) -> dict:
    """What the engine sizes at load besides the experts, from `strata --serve ARGS --plan-sizes` with the main
    config's args, env and cwd: session_base_bytes, session_layer_bytes and kv_host_layer, and a default
    vram_keep_mib for the main and for a node (vram_keep_main_mib, vram_keep_node_mib).  Not asked when cluster.json
    gives them all (`known`)."""
    keys = {"session_base_bytes", "session_layer_bytes", "kv_host_layer", "vram_keep_main_mib", "vram_keep_node_mib"}
    if keys <= known:
        return {}
    try:
        r = subprocess.run([exe, "--serve", *cfg["args"], "--plan-sizes"], capture_output=True, text=True,
                           env={**os.environ, **cfg.get("env", {})}, cwd=cfg.get("cwd"), timeout=300)
    except (OSError, subprocess.TimeoutExpired) as e:
        sys.exit(f"stage_tune: {exe} --plan-sizes: {e}")
    f = dict(x.split("=", 1) for x in r.stdout.splitlines() if x.split("=", 1)[0] in keys)
    if r.returncode or f.keys() != keys:
        sys.exit(f"stage_tune: {exe} --plan-sizes failed (an engine older than this tool?)\n{r.stderr[-2000:]}")
    return f


def plan(cluster: dict, out: Path, facts_only: bool) -> None:
    """Writes the planner's facts - the model's from the main config's files, this PC's (the main) read here now,
    each node's from its agent, the links measured, and what cluster.json's "plan" gives - then, unless
    `facts_only`, runs `strata --plan-split` on them and prints its plan and estimate."""
    ctx = stage_node.client_context(stage_node.tls_dir(cluster.get("tls_dir"), "stage_tune"), "stage_tune")
    nodes = [Node(n, ctx) for n in cluster["nodes"]]
    main, given = cluster["main"], cluster.get("plan", {})
    gpus, ram = stage_node.gpu_info(), stage_node.ram_info()
    pcs = [("main", {"gpus": gpus, "idle": stage_node.idle_reading(gpus, ram)}, main)]
    for n, spec in zip(nodes, cluster["nodes"]):
        info = n.call("/info", timeout=30)
        if not info.get("ok"):
            sys.exit(f"stage_tune: {n.name} ({n.agent}) does not answer: {info.get('error')}")
        pcs.append((n.name, info, spec))
    links = link_facts(measure_links(nodes))
    cfg = json.loads(Path(main["config"]).read_text(encoding="utf-8"))
    known = {*given.get("facts", {}), *given.get("node_facts", {})}
    known |= {"vram_keep_main_mib"} if "vram_keep_mib" in main else set()
    known |= {"vram_keep_node_mib"} if all("vram_keep_mib" in n for n in cluster["nodes"]) else set()
    sizes = engine_facts(main["exe"], cfg, known)
    keep = {role: sizes.pop(f"vram_keep_{role}_mib", None) for role in ("main", "node")}
    kv = {k: sizes.pop(k) for k in ["kv_host_layer"] if k in sizes}
    rows = row_facts({**os.environ, **cfg.get("env", {})}, given.get("facts", {}))
    gathered = {**model_facts(cfg["args"]), **rows, **sizes}
    lines = [f"{k}={v}" for k, v in {**gathered, **given.get("facts", {})}.items()]
    if given.get("calib"):
        lines.append("calib " + given["calib"])
    for name, info, spec in pcs:
        f = {**pc_facts(name, info, spec, keep["main" if spec is main else "node"]), **kv, **given.get("node_facts", {}), **links.get(name, {}),
             **spec.get("facts", {})}
        lines.append(f"node={name} " + " ".join(f"{k}={v}" for k, v in f.items()))
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    say(f"facts: {out}")
    if facts_only:
        return
    r = subprocess.run([main["exe"], "--plan-split", str(out)], capture_output=True, text=True)
    sys.stderr.write(r.stderr)
    if r.stdout.strip():
        res = json.loads(r.stdout)
        if res["ok"]:
            say("plan: " + ", ".join(f"{x['name']} layers {x['first']}-{x['last']}" for x in res["nodes"])
                + f" (--layer-split {','.join(map(str, res['at']))})")
            say(f"estimate: {res['window_ms']:.1f} ms a window, {res['decode_tok_s']:.1f} tok/s, a request "
                f"{res['request_ms'] / 1000:.1f} s")
        else:
            say("no plan: " + res["why"])
        print(r.stdout.strip())
    sys.exit(r.returncode)


def apply(cluster: dict, outdir: Path) -> None:
    ctx = stage_node.client_context(stage_node.tls_dir(cluster.get("tls_dir"), "stage_tune"), "stage_tune")
    nodes = json.loads((outdir / "nodes.json").read_text(encoding="utf-8"))
    started = []
    for spec in reversed(nodes):   # the last first: a relay connects to the next when it starts
        n = Node({"name": spec["name"], "agent": spec["agent"], "host": "-", "port": spec["port"]}, ctx)
        req = {k: spec[k] for k in ("begin", "end", "next", "port", "prefill", "cache", "extra", "model") if k in spec}
        r = n.call("/start", req)
        if not r.get("ok"):
            hint = MODEL_HINT if "node.json names no" in str(r.get("error")) else ""
            sys.exit(f"{n.name}: " + (r.get("error") or "") + hint + "\n" + "\n".join(r.get("log", [])[-15:])
                     + "".join("\n" + line for line in stop_workers(started)))
        started.append((n, spec["port"]))
        say(f"{n.name}: layers {spec['begin']}-{spec.get('end', 'last')} up in {r.get('seconds')} s"
            + (f"; clocks: {r['clocks']}" if r.get("clocks") else ""))
    say(f"the workers run; serve {outdir / 'main.json'} (serve/server.py --engine strata --config ...)")


def stop_workers(workers: list) -> list[str]:
    """Stops each (node, port) worker through its agent; a line for each saying it stopped or still runs."""
    out = []
    for n, port in workers:
        r = n.call("/stop", {"port": port})
        out.append(f"{n.name}: the worker on port {port} " + ("stopped" if r.get("ok") else
                                                             f"still runs ({r.get('error')})"))
    return out


def check_splits(text: str, members: int, n_layers: int | None) -> list[int]:
    """--layer-split K[,K2...] as numbers; one plain line (SystemExit) when they are not whole numbers, not strictly
    ascending, not inside the model's layers (1 to n_layers - 1, when the model's layers are known) or not one for
    each member."""
    try:
        splits = [int(k) for k in text.split(",")]
    except ValueError:
        sys.exit(f"stage_tune: --layer-split {text}: whole numbers expected, as 26 or 20,34")
    if any(a >= b for a, b in zip(splits, splits[1:])):
        sys.exit(f"stage_tune: --layer-split {text}: each split must be above the one before")
    if splits[0] < 1 or (n_layers is not None and splits[-1] >= n_layers):
        sys.exit(f"stage_tune: --layer-split {text}: a split is from 1" + (f" to {n_layers - 1}" if n_layers else "")
                 + ", so each side holds a layer")
    if len(splits) != members:
        sys.exit(f"stage_tune: --layer-split {text}: {len(splits)} split(s) for {members} member(s), one each")
    return splits


def agreed_flags(args: list) -> list:
    """The main's flags its workers must agree on, sent in each /start's "extra" after node.json's "args", so the
    main's value wins (the engine keeps a flag's last value).  From docs/REMOTE_STAGE.md, "What must agree", and the
    hello checks in engine/src/net/stage_link.cpp: --kv must match (hello_matches refuses another K/V type), --spec
    must be at least the main's, and a main with --vision refuses a worker without it.  The prompt chunk and
    --max-context, also in that list, go as the /start's "prefill" and its --max-context; the model pack and K are
    the files and the split themselves."""
    out = [x for f in ("--kv", "--spec") if arg_value(args, f) is not None for x in (f, arg_value(args, f))]
    return out + (["--vision"] if "--vision" in args else [])


def off_lan_rows(env: dict, hosts: list[str]) -> bool:
    """Whether the main's rows should cross as bf16: a host, or the address a host name resolves to, is not loopback,
    private or link-local (a name that does not resolve changes nothing), and the run config's `env` has no
    STRATA_REMOTE_ROWS or per-stream variant, not even an empty one (the person's own choice wins; only the files
    decide, not the environment this runs in).  Python's ipaddress does not call 100.64.0.0/10 private, and that is
    wanted: a tailnet address counts as off the LAN."""
    if any(k.startswith("STRATA_REMOTE_ROWS") for k in env):
        return False

    def on_lan(host: str) -> bool:
        try:
            a = ipaddress.ip_address(host)
        except ValueError:
            try:
                a = ipaddress.ip_address(socket.getaddrinfo(host, None)[0][4][0].split("%", 1)[0])
            except (OSError, ValueError, IndexError):
                return True
        return a.is_loopback or a.is_private or a.is_link_local

    return not all(on_lan(h) for h in hosts)


def start(cluster: dict, outdir: Path, split: str, config: str | None) -> None:
    """A split given by hand, without tuning: the split checked (check_splits) and every node's agent asked for
    /info, then OUTDIR/main.json (with "stage_agents", and bf16 rows when off_lan_rows says so) and OUTDIR/nodes.json
    written as `tune` writes them, and the workers started by `apply` with the main's agreed_flags and a node entry's
    "model" (a model in its data folder, named as /start names one).  The main config is cluster.json's "main"
    block, or `config` (a run config of its own)."""
    tls = stage_node.tls_dir(cluster.get("tls_dir"), "stage_tune")
    main = Main({"config": config} if config else cluster["main"], tls, outdir)
    if not (main.spec.get("exe") or main.base.get("exe")):
        sys.exit("stage_tune: no engine: the run config (or cluster.json's \"main\" block) gives no \"exe\"")
    native = arg_value(main.base["args"], "--native")
    splits = check_splits(split, len(cluster["nodes"]),
                          model_layers(native)[0] if native and Path(native).exists() else None)
    ctx = stage_node.client_context(tls, "stage_tune")
    nodes = [Node(n, ctx) for n in cluster["nodes"]]
    for n in nodes:
        info = n.call("/info", timeout=30)
        if not info.get("ok"):
            sys.exit(f"stage_tune: {n.name} ({n.agent}) does not answer: {info.get('error')}")
        gpus = ", ".join(str(g.get("name")) for g in info.get("gpus", []))
        say(f"{n.name}: {info.get('host')}, {gpus or 'no GPU'}")
    outdir.mkdir(parents=True, exist_ok=True)
    chunk = int(arg_value(main.base["args"], "--prefill") or 2048)
    max_context = int(arg_value(main.base["args"], "--max-context") or 131072)
    cfg = {**main.config(splits, chunk, nodes[0], False, max_context), "stage_agents": True}
    if off_lan_rows(cfg["env"], [n.host for n in nodes]):
        cfg["env"]["STRATA_REMOTE_ROWS"] = "bf16"
        say("a member is off the LAN: the rows cross as bf16 (half the bytes); \"STRATA_REMOTE_ROWS\": \"fp32\" in the "
            "run config's env turns that off")
    (outdir / "main.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    reqs = []
    for i, (n, spec, lo) in enumerate(zip(nodes, cluster["nodes"], splits)):
        req = {"name": n.name, "agent": n.agent, "begin": lo, "port": n.port, "prefill": chunk, "cache": n.cache,
               "extra": n.extra + ["--max-context", str(max_context)] + agreed_flags(main.base["args"])}
        if spec.get("model"):
            req["model"] = spec["model"]
        reqs.append({**req, "end": splits[i + 1], "next": nodes[i + 1].stage_addr} if i + 1 < len(nodes) else req)
    (outdir / "nodes.json").write_text(json.dumps(reqs, indent=1), encoding="utf-8")
    apply(cluster, outdir)
    say(f"start the server: python {Path(__file__).resolve().parents[1] / 'serve' / 'server.py'} --engine strata "
        f"--config {(outdir / 'main.json').resolve()}")


def stop(cluster: dict, outdir: Path) -> None:
    """The workers OUTDIR/nodes.json names stopped through their agents, each on its own port, so a worker that
    another main process or `tune` started on the same PC keeps running."""
    ctx = stage_node.client_context(stage_node.tls_dir(cluster.get("tls_dir"), "stage_tune"), "stage_tune")
    nodes = json.loads((outdir / "nodes.json").read_text(encoding="utf-8"))
    for line in stop_workers([(Node({"name": s["name"], "agent": s["agent"], "host": "-"}, ctx), s["port"])
                              for s in nodes]):
        say(line)


def check(cluster: dict, outdir: Path) -> None:
    """This PC and every node of the cluster checked (its /info) and every pair of them link-tested in rounds
    (tools/pool_check.py): OUTDIR/check.json written after every round, one line printed per PC and per pair.  A
    node with the fingerprint of one before it (or of this PC) is left out, with a line saying so; a node without a
    name is "PC n", n its place in the cluster file.  A PC whose /info got no answer, or one that is not JSON, has its
    pairs saved with that error and is left out of the rounds (one whose /info got an HTTP error is still tested).
    Exits 1 after writing the file when no pair was measured."""
    tls = stage_node.tls_dir(cluster.get("tls_dir"), "stage_tune")
    ctx = stage_node.client_context(tls, "stage_tune")
    missing = [n.get("name") for n in cluster["nodes"] if not n.get("fingerprint")]
    if missing:
        sys.exit(f"stage_tune: no \"fingerprint\" for {', '.join(map(str, missing))} in the cluster file "
                 "(stage_join.py invite --cluster writes it)")
    first = stage_node.PEM_CERT.search((tls / "cert.pem").read_text(encoding="ascii")).group(0)
    here = types.SimpleNamespace(id=hashlib.sha256(ssl.PEM_cert_to_DER_cert(first)).hexdigest()[:16],
                                 name="this PC", agent=None)
    nodes, names = [], {}
    listed = [Node({**s, "name": s.get("name") or f"PC {i}"}, ctx) for i, s in enumerate(cluster["nodes"], 1)]
    for n in [here] + listed:
        if n.id in names:
            say(f"{n.name}: left out, it has the fingerprint of {names[n.id]}")
            continue
        names[n.id] = n.name
        nodes.append(n)
    now = int(time.time())
    pcs = {}
    for n in nodes:
        try:
            info = {"ok": True, "system": platform.platform(), "gpus": stage_node.gpu_info(),
                    "ram": stage_node.ram_info()} if n is here else n.call("/info", timeout=30)
            e = pool_check.pc_entry(info, now) if info.get("ok") else {
                "at": now, "error": pool_check.reason(info.get("error") or "no answer")}
        except (http.client.HTTPException, ValueError, AttributeError, TypeError) as x:
            info, e = {"error": x}, {"at": now, "error": "bad answer"}
        pcs[n.id] = e = {"name": n.name, **e}
        say(f"{n.name}: " + (str(info.get("error")) if "error" in e else
                             f"{', '.join(str(g['name']) for g in e['info']['gpus']) or 'no GPU'}, "
                             f"{e['info']['ram_mib']} MiB RAM"))
    outdir.mkdir(parents=True, exist_ok=True)
    gone = {i for i, p in pcs.items() if "error" in p and not p["error"].startswith("HTTP")}
    untested = [{"a": x.id, "b": y.id, "at": now, "error": pcs[x.id if x.id in gone else y.id]["error"]}
                for k, x in enumerate(nodes) for y in nodes[k + 1:] if {x.id, y.id} & gone]

    def saved(done: int, total: int, links: list) -> None:
        pool_check.write_results(outdir / "check.json", {"v": 1, "pcs": pcs, "links": untested + links})
        say(f"round {done} of {total} done")

    pool_check.write_results(outdir / "check.json", {"v": 1, "pcs": pcs, "links": untested})
    links = untested + pool_check.check_links([n for n in nodes if n.id not in gone], on_round=saved)
    for e in links:
        pair = f"{pcs[e['a']]['name']} - {pcs[e['b']]['name']}"
        if "error" in e:
            say(f"{pair}: {e['error']}")
            continue
        r = e["rtt_ms"]
        rates = ", ".join(f"{m} MiB " + "/".join(f"{x:.0f}" if x else "-" for x in ab) for m, ab in e["mbit"].items())
        say(f"{pair}: {e['kind'] or 'unknown'}, round trip {r['median']:.2f} ms (90% under {r['p90']:.2f}, "
            f"{r['loss']:.0%} lost), Mbit/s each way: {rates}")
    say(f"wrote {outdir / 'check.json'}")
    if all("error" in e for e in links):
        sys.exit("stage_tune: no pair was measured")


def main() -> None:
    if sys.argv[1:2] == ["check"] and len(sys.argv) == 4:
        check(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")), Path(sys.argv[3]))
        return
    if sys.argv[1:2] == ["plan"] and len(sys.argv) in (4, 5) and sys.argv[4:] in ([], ["--facts-only"]):
        plan(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")), Path(sys.argv[3]), len(sys.argv) == 5)
        return
    if sys.argv[1:2] == ["stop"] and len(sys.argv) == 4:
        stop(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")), Path(sys.argv[3]))
        return
    if sys.argv[1:2] == ["start"] and len(sys.argv) in (6, 8) and sys.argv[4] == "--layer-split" \
            and sys.argv[6:7] in ([], ["--config"]):
        start(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")), Path(sys.argv[3]), sys.argv[5],
              sys.argv[7] if len(sys.argv) == 8 else None)
        return
    if len(sys.argv) != 4 or sys.argv[1] not in ("tune", "apply"):
        sys.exit(__doc__)
    cluster = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    outdir = Path(sys.argv[3])
    if sys.argv[1] == "apply":
        apply(cluster, outdir)
        return
    if os.name == "nt":   # it starts and stops serve/server.py and the engine with pgrep / kill
        sys.exit("stage_tune: tune runs on a Linux main PC (the nodes may run Windows); apply runs anywhere")
    t = Tuner(cluster, outdir)
    try:
        best = t.tune()
    finally:
        t.main.stop()
    if best is None:
        sys.exit("stage_tune: no configuration ran; see " + str(t.runs_path))
    t.write(best)
    say(f"pick: stages {t.stages(best['splits'])}, chunk {best['chunk']} {' '.join(best['extra'])}, "
        f"request {best['request_s']:.1f} s -> {outdir}/main.json, nodes.json, report.md")


if __name__ == "__main__":
    main()
