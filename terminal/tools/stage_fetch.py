"""Download a model's GGUF files from Hugging Face into a node's data_dir, each checked against the SHA-256 that
Hugging Face's API gives for it.

    python tools/stage_fetch.py get REPO@COMMIT FILE... --data-dir DIR [--pack NAME [--compat-bf16]] [--profile NAME]
                                [--jsonl]
    python tools/stage_fetch.py start --agent URL [--agent URL ...] [--tls-dir DIR] [--cluster FILE]
                                  REPO[@COMMIT] FILE...
    python tools/stage_fetch.py status --agent URL [--agent URL ...] [--tls-dir DIR] [--watch]
    python tools/stage_fetch.py cancel --agent URL [--agent URL ...] [--tls-dir DIR]

REPO is owner/name and COMMIT a full commit hash, never a branch, so every PC gets the same bytes.  FILE is a .gguf
path in the repository.  The files land in DIR/models/<owner>--<name>/ under their base names, as setup keeps them
(the pack's fingerprint holds the shard names).

The sizes and SHA-256 come from huggingface.co's API at that commit (tools/hf_pin_fetch.py), not from the caller or
a mirror.  The bytes come from HF_ENDPOINT or huggingface.co through setup's download() (resumable, several
connections, a damaged piece fetched again) and are checked with its verify_sha256().  So the check protects the
transfer: the files are the ones the repository holds at that commit.  It says nothing about what they are: the
repository's owner chose both the bytes and the hash, so whoever picks the repository picks the model's content.

A file whose mark names its SHA-256 is skipped without the network; one this tool checked for another commit (its
mark names another SHA-256) is deleted first.  The names are checked before anything reaches the network, and
nothing else from the caller goes into a URL or a path.  Less than FREE_MARGIN left on the disk after the download
is refused before anything is written.

--pack NAME builds the engine's pack in DIR/packs/NAME once every file has passed its check, with this install's
tools/iq_pack.py from shard 1 (setup's step; numpy needed), and --compat-bf16 is passed on to it.  --profile NAME
copies this install's data/NAME to DIR/data/NAME.  With both, a /start can name the model (the "model" line at the
end); a NemoChonk GGUF needs neither.  A second `get` into the same folder while one runs (one an agent left
running when it was killed) stops at once.

`start`, `status` and `cancel` run on the admin's PC and drive the agents' /fetch (tools/stage_node.py, which runs
`get`) with this PC's key folder (--tls-dir, else STRATA_STAGE_TLS).  In `start`, FILE may be a pattern
('UD-IQ4_XS/*.gguf') matched against the repository's files here; each agent gets the exact list and checks it
again.  Without @COMMIT the commit is setup's pin for the repository (what setup installs on this PC), else the
repository's current one.  `start` then follows the agents until none is downloading; Ctrl+C stops following, not
the downloads.  With --cluster (tools/stage_tune.py's cluster file) and --pack (not for a NemoChonk GGUF, which needs
every shard among the files instead), each agent whose download finished gets the model as its member's "model" there
(tools/pool_members.py set_model: only an approved member's entry).
--jsonl writes setup's JSON events on stdout, plus a "file" event each time a file moves on (downloading, checking,
ok).
"""
from __future__ import annotations

import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None

import argparse
import fnmatch
import http.client
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
import stage_node  # noqa: E402

FREE_MARGIN = stage_node.FREE_MARGIN
WATCH_S = 5
PACK_TOOL = Path(__file__).resolve().parent / "iq_pack.py"


def build_pack(shard: Path, out: Path, pack_args) -> None:
    """The engine's pack from a checked shard, by this install's tools/iq_pack.py, built in a fresh folder beside `out`
    that replaces `out` only once it is whole; ValueError (the downloaded files and the old pack stay) when the tool or
    numpy is missing, the tool fails or the old pack cannot be moved (a worker using it, on Windows)."""
    import importlib.util

    if not PACK_TOOL.is_file():
        raise ValueError(f"the files are checked but this install has no tools/{PACK_TOOL.name} to build the pack")
    if importlib.util.find_spec("numpy") is None:
        raise ValueError(f"the files are checked but the pack needs numpy, which {sys.executable} does not have "
                         "(node.json \"python\" picks the agent's Python)")
    new, old = out.with_name(f".{out.name}.building"), out.with_name(f".{out.name}.old")
    shutil.rmtree(new, ignore_errors=True)
    rc = subprocess.run([sys.executable, str(PACK_TOOL), "--gguf", str(shard), "--out", str(new), *pack_args],
                        stdin=subprocess.DEVNULL).returncode
    if rc:
        shutil.rmtree(new, ignore_errors=True)
        raise ValueError(f"the files are checked but {PACK_TOOL.name} failed (exit {rc}) building {out.name}; its "
                         "output is above, or in the agent's fetch.log")
    shutil.rmtree(old, ignore_errors=True)
    try:
        if out.exists():
            out.rename(old)
        new.rename(out)
    except OSError as e:
        if old.exists() and not out.exists():
            old.rename(out)
        raise ValueError(f"the pack is built but {out} could not be replaced ({e}); is a worker using it?") from None
    shutil.rmtree(old, ignore_errors=True)


def model_dir(data_dir: Path, repo: str) -> Path:
    """Where a repository's files go under data_dir (the folder name setup uses for a repository)."""
    return Path(data_dir) / "models" / repo.replace("/", "--")


def on_disk(p: Path) -> int:
    """The bytes `p` takes on the disk (a .part or a shipped file is sparse where nothing was written), 0 without it."""
    try:
        st = p.stat()
    except OSError:
        return 0
    return st.st_blocks * 512 if hasattr(st, "st_blocks") else st.st_size


def marked_sha256(text: str | None) -> str | None:
    """The SHA-256 a setup finish mark names, None when it names none."""
    m = re.search(r"sha256 ([0-9a-f]{64})", text or "")
    return m.group(1) if m else None


def hold_lock(folder: Path):
    """An exclusive lock on folder/.fetch.lock while the returned file is open; ValueError when another process
    holds it."""
    f = open(folder / ".fetch.lock", "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise ValueError(f"another download into {folder} is still running") from None
    return f


def fetch(repo, revision, files, data_dir: Path, pack=None, pack_args=(), profile=None) -> list[Path]:
    """Download `files` of `repo` at `revision` and check each against Hugging Face's SHA-256, then build the pack and
    copy the profile when asked; their paths.  ValueError, before any file is downloaded, for a name or option this
    tool does not take, a file the commit does not hold as a stored (LFS) file, or too little disk; setup's stop
    (SystemExit) for a download or a check that fails; ValueError for a pack that cannot be built.  The record of a part
    the agent was shipped before (stage_node.Store.side) goes once its file is whole: a file with one is hashed again,
    whatever its finish mark says, as the parts may have come after the mark."""
    names = stage_node.check_request(repo, revision, files)
    stage_node.check_pack(names, pack, pack_args, profile)
    import hf_pin_fetch
    import setup

    try:
        tree = hf_pin_fetch.tree(repo, revision)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, http.client.HTTPException) as e:
        raise ValueError(f"cannot read the files of {repo} at {revision} from Hugging Face: {e}") from e
    absent = [f for f in files if f not in tree]
    if absent:
        raise ValueError(f"{repo} at {revision} has no stored file {', '.join(absent)}")
    dest = model_dir(data_dir, repo)
    paths = [dest / n for n in names]
    need = sum(0 if p.is_file() and marked_sha256(setup.mark_text(p)) == tree[f][1] else
               max(0, tree[f][0] - on_disk(p.with_name(p.name + ".part"))) for f, p in zip(files, paths))
    base = dest
    while not base.exists() and base != base.parent:
        base = base.parent
    free = shutil.disk_usage(base).free
    if free - need < FREE_MARGIN:
        raise ValueError(f"not enough disk space in {dest}: {need / 1e9:.1f} GB to download, {free / 1e9:.1f} GB "
                         f"free, and {FREE_MARGIN >> 30} GiB must stay free")
    dest.mkdir(parents=True, exist_ok=True)
    lock = hold_lock(dest)
    key = (repo, revision)
    kept = setup.REV_PINS.get(key)
    setup.REV_PINS[key] = {**(kept or {}), **{n: tree[f] for f, n in zip(files, names)}}
    try:
        for f, p in zip(files, paths):
            size, sha = tree[f]
            if marked_sha256(setup.mark_text(p)) not in (None, sha):
                p.unlink(missing_ok=True)
                p.with_name(p.name + ".done").unlink(missing_ok=True)
            record = stage_node.Store.side(p)
            if record.exists():
                setup.unmark(p)
            setup.event("file", name=p.name, state="downloading", size=size)
            setup.download(f"{setup.hf_endpoint()}/{repo}/resolve/{revision}/{f}", p, p.name)
            setup.event("file", name=p.name, state="checking", size=size)
            setup.verify_sha256(p, size, sha)
            record.unlink(missing_ok=True)
            setup.event("file", name=p.name, state="ok", size=size)
        if pack is not None:
            setup.event("pack", name=pack, state="building")
            build_pack(dest / stage_node.first_shard(names), Path(data_dir) / "packs" / pack, pack_args)
            setup.event("pack", name=pack, state="ok")
        if profile is not None:
            dst = Path(data_dir) / "data" / profile
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(stage_node.DATA / profile, dst.with_name(dst.name + ".tmp"))
            os.replace(dst.with_name(dst.name + ".tmp"), dst)
            stage_node.Store.side(dst).unlink(missing_ok=True)
    finally:
        if kept is None:
            setup.REV_PINS.pop(key, None)
        else:
            setup.REV_PINS[key] = kept
        lock.close()
    return paths


def resolve(source: str, patterns: list[str]) -> tuple[str, str, list[str]]:
    """REPO[@COMMIT] and file patterns: the repository, the commit (setup's pin for the repository, else its current
    one) and the paths in it that match, in order; ValueError when one matches nothing or the names are not ones
    `get` takes."""
    import hf_pin_fetch
    import setup

    repo, _, rev = source.partition("@")
    if not stage_node.REPO.fullmatch(repo) or rev and not stage_node.COMMIT.fullmatch(rev):
        raise ValueError(f"REPO or REPO@COMMIT (a full commit hash) expected, not {source!r}")
    rev = rev or setup.HF_REVISIONS.get(repo)
    if not rev:
        with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}", timeout=60) as r:
            rev = json.load(r)["sha"]
    tree = hf_pin_fetch.tree(repo, rev)
    files = []
    for pattern in patterns:
        hit = [f for f in sorted(tree) if fnmatch.fnmatchcase(f, pattern)]
        if not hit:
            raise ValueError(f"nothing in {repo} at {rev} matches {pattern}")
        files += [f for f in hit if f not in files]
    stage_node.check_request(repo, rev, files)
    return repo, rev, files


def start_body(source: str, patterns: list[str], pack: str | None, pack_args: list[str], profile: str | None) -> dict:
    """The body `start` sends to each agent's /fetch: the files of REPO[@COMMIT] that match `patterns` (resolve, which
    raises as it does) with the pack and profile options."""
    repo, rev, files = resolve(source, patterns)
    return {"repo": repo, "revision": rev, "files": files, "pack": pack, "pack_args": list(pack_args),
            "profile": profile}


def call(url: str, ctx, body: dict | None = None) -> dict:
    """GET an agent's /fetch, or POST `body` to it; its JSON answer (a refusal's too)."""
    data = None if body is None else json.dumps(body).encode()
    try:
        with stage_node.https_opener(ctx).open(stage_node.agent_url(url) + "/fetch", data=data, timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        with e:
            try:
                return json.load(e)
            except ValueError:
                return {"ok": False, "error": f"HTTP {e.code}"}
    except (OSError, ValueError, http.client.HTTPException) as e:
        return {"ok": False, "error": str(e)}


def printable(text) -> str:
    """`text` with every control character escaped: what an agent sends must not drive the admin's terminal."""
    return "".join(c if c.isprintable() else c.encode("unicode_escape").decode("ascii") for c in str(text))


def running(answer) -> bool:
    """Whether an agent's answer shows a download running."""
    job = answer.get("fetch") if isinstance(answer, dict) else None
    return isinstance(job, dict) and job.get("state") == "running"


def summary(answer) -> str:
    """An agent's answer in one line: its job's state and bytes, else the error; escaped for the terminal."""
    try:
        job = answer.get("fetch")
        if not answer.get("ok") or job is None:
            return printable(answer.get("error") or "no download since the agent started")
        files = job["files"].values()
        done, total = sum(f["done_bytes"] or 0 for f in files), sum(f["size"] or 0 for f in files)
        ok = sum(f["state"] == "ok" for f in files)
        line = (f"{job['state']}: {ok}/{len(files)} files, {done / 1e9:.2f} / {total / 1e9:.2f} GB "
                f"({job['repo']} at {job['revision'][:12]})")
        line += f", pack {job['pack_state']}" if job.get("pack_state") else ""
        return printable(line + (f" - {job['error']}" if job.get("error") else ""))
    except (AttributeError, TypeError, KeyError, ValueError):
        return "a malformed answer"


def watch(agents: list[str], ctx) -> dict:
    """Print each agent's job every WATCH_S seconds until none is downloading; the last answers."""
    while True:
        answers = {a: call(a, ctx) for a in agents}
        for a, answer in answers.items():
            print(f"{a}: {summary(answer)}", flush=True)
        if not any(map(running, answers.values())):
            return answers
        time.sleep(WATCH_S)


def model_entry(repo: str, files: list[str], pack: str | None, profile: str | None) -> dict:
    """The "model" a /start names for these files once they are fetched with this pack and profile; its "native" is
    None for files that are no whole model: neither built into a pack nor every shard of one NemoChonk GGUF, which runs
    without."""
    from serve.nemochonk_kind import is_nemochonk_model_path

    names = [f.split("/")[-1] for f in files]
    try:
        native = stage_node.first_shard(names) if pack or all(map(is_nemochonk_model_path, names)) else None
        if native and not pack and not {s.name for s in stage_node.model_shards(Path(native))} <= set(names):
            native = None
    except ValueError:
        native = None
    return {"dir": model_dir(Path(), repo).name, "native": native, "pack": pack, "profile": profile}


def member_model(body: dict) -> dict:
    """The "model" a member's cluster entry gets for the download `body` (model_entry, its empty names left out)."""
    return {k: v for k, v in model_entry(body["repo"], body["files"], body["pack"], body["profile"]).items() if v}


def record_models(cluster: Path, answers: dict, body: dict) -> None:
    """The model of `body` as the "model" of each agent's member in `cluster` (pool_members.set_model, with the
    cluster's key folder) when that agent's job is this download and it is done; a line for each agent."""
    import pool_members

    d = stage_node.tls_dir(json.loads(cluster.read_text(encoding="utf-8")).get("tls_dir"), "stage_fetch")
    model = member_model(body)
    names = [f.split("/")[-1] for f in body["files"]]
    for u, answer in answers.items():
        job = answer.get("fetch") if isinstance(answer, dict) else None
        if not isinstance(job, dict) or job.get("state") != "done" or not isinstance(job.get("files"), dict) \
                or list(job["files"]) != names or any(job.get(k) != v for k, v in body.items() if k != "files"):
            print(f"{u}: this download did not finish there, so its model is not in {cluster.name}")
            continue
        print(f"{u}: {pool_members.set_model(cluster, d, u, model)[1]}")


def get_command(a) -> None:
    repo, _, revision = a.source.partition("@")
    import setup

    if a.jsonl:
        setup.jsonl_start()
    try:
        paths = fetch(repo, revision, a.files, a.data_dir, a.pack, a.pack_args, a.profile)
    except (ValueError, setup.acquisition.AcquisitionRefused) as e:
        setup.event("error", message=str(e), exit_code=1)
        sys.exit(f"stage_fetch: {e}")
    model = model_entry(repo, a.files, a.pack, a.profile)
    setup.ok(f"{len(paths)} files checked in {paths[0].parent}; model: {json.dumps(model)}")
    setup.event("done", dir=str(paths[0].parent), model=model)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    get = sub.add_parser("get", help="download and check files of one repository at one commit")
    get.add_argument("source", help="REPO@COMMIT")
    get.add_argument("files", nargs="+", help="a .gguf path in the repository")
    get.add_argument("--data-dir", required=True, type=Path)
    get.add_argument("--jsonl", action="store_true", help="setup's JSON events on stdout")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--agent", action="append", required=True, help="https://HOST:PORT of a node agent")
    common.add_argument("--tls-dir", help="this PC's key folder (default: STRATA_STAGE_TLS)")
    start = sub.add_parser("start", parents=[common], help="have the agents download files of one repository")
    start.add_argument("source", help="REPO or REPO@COMMIT")
    start.add_argument("files", nargs="+", help="a .gguf path or pattern in the repository")
    start.add_argument("--cluster", type=Path, help="once a download is done, write its model into that agent's "
                                                    "member entry of this cluster file (needs --pack, except "
                                                    "for a NemoChonk GGUF)")
    for p in (get, start):
        p.add_argument("--pack", help="build the pack data_dir/packs/PACK after the download")
        p.add_argument("--profile", help="copy the install's data/PROFILE to data_dir/data/")
        for flag in stage_node.PACK_FLAGS:
            p.add_argument(flag, dest="pack_args", action="append_const", const=flag, default=[])
    status = sub.add_parser("status", parents=[common], help="show the agents' downloads")
    status.add_argument("--watch", action="store_true", help="until none is downloading")
    sub.add_parser("cancel", parents=[common], help="stop the agents' downloads")
    a = ap.parse_args()
    if a.cmd == "get":
        get_command(a)
        return
    ctx = stage_node.client_context(stage_node.tls_dir(a.tls_dir, "stage_fetch"), "stage_fetch")
    body = {"cancel": True} if a.cmd == "cancel" else None
    if a.cmd == "start":
        try:
            body = start_body(a.source, a.files, a.pack, a.pack_args, a.profile)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, http.client.HTTPException) as e:
            sys.exit(f"stage_fetch: {printable(e)}")
        if a.cluster and "native" not in member_model(body):
            sys.exit("stage_fetch: --cluster needs --pack: a member's model is named by its pack (only a NemoChonk GGUF "
                     "with every shard runs without one)")
        print(f"{body['repo']} at {body['revision']}: {', '.join(body['files'])}")
    if a.cmd == "start" or getattr(a, "watch", False):
        for u in a.agent if body else []:
            print(f"{u}: {summary(call(u, ctx, body))}")
        try:
            answers = watch(a.agent, ctx)
        except KeyboardInterrupt:
            print("stopped following; the downloads go on (stage_fetch.py status --watch)"
                  + ("; the models are not written: this start run again once they are done writes them, but first "
                     "checks every file again and rebuilds the pack, so run it before the pool uses that pack"
                     if a.cmd == "start" and a.cluster else ""))
            return
        if a.cmd == "start" and a.cluster:
            try:
                record_models(a.cluster, answers, body)
            except (OSError, ValueError) as e:
                sys.exit(f"stage_fetch: {a.cluster}: {e}")
        return
    for u in a.agent:
        print(f"{u}: {summary(call(u, ctx, body))}")


if __name__ == "__main__":
    main()
