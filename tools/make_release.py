#!/usr/bin/env python3
"""Pack built engines as the ready-made zips setup.py downloads, with their BUILD.json and the release's SHA256.txt.

    python tools/make_release.py --engine build-rel --vision build-rel-vision --out dist [--platform windows|linux]
    python tools/make_release.py --nemochonk build-rel-nemochonk --out dist [--platform windows|linux]
    python tools/make_release.py --qwen4 build-rel-qwen4 --out dist [--platform windows|linux]
    python tools/make_release.py --sums dist         (SHA256.txt again, for every strata-*.zip in dist)

--engine is a CUDA build folder of the engine (cmake --build <it> --target strata, configured with
-DSTRATA_ENABLE_CUDA=ON -DSTRATA_PORTABLE=ON), --vision one of terminal/tools/vision (-DSTRATA_VISION_CUDA=ON, portable is its
default).  .github/workflows/release.yml runs it on the builds' files: each folder needs the programs, CMakeCache.txt and
CMakeFiles/<cmake version>/CMakeCUDACompiler.cmake, nothing else.  The zip (the same layout as upstream's releases):

    strata(.exe), strata-vision(.exe), BUILD.json

BUILD.json is what setup.py reads: "version" (CMakeLists.txt's, the one every MIN_ENGINE comparison reads), "link"
(LINK_VERSION, Strata Link's release: an installed engine older than the checkout's is replaced), "source": "release",
"archs" (the real code, CMAKE_CUDA_ARCHITECTURES) and "ptx" (PTX too: newer cards JIT it), "cuda" (the toolkit, major.minor),
"vision": "gpu" with "vision_archs", "portable", and for a CUDA 12 build "toolkit": 12 and "experimental".  The asset's
name follows from the platform and the CUDA major version (setup.py's PREBUILT_ASSET / CUDA12_ASSET).

--nemochonk is a CUDA 13 build folder of the engine for NemoChonk GGUF files (engine/ with -DSTRATA_BUILD_NEMOCHONK=ON,
target strata-nemochonk).  It gets a zip of its own, strata-nemochonk-gguf-<platform>-x64.zip, which stratanet join
and update download, not setup.py: strata-nemochonk(.exe), BUILD.json, LICENSE and NOTICE-nemochonk-gguf.txt.
Upstream's strata-nemochonk package (tools/packaging/nemochonk) is another program under the same name: ncx, for .strata
packs, whose --version line ends in "(ncx runtime ...)".  This one prints "strata-nemochonk <LINK_VERSION>".

--qwen4 is a CUDA 13 build folder of the engine compiled for Qwen4-35B-A3B (engine/ with -DSTRATA_GEOMETRY=q4_lite
-DSTRATA_WINDOW_MAX_T=128, target strata).  Its zip, strata-qwen4-<platform>-x64.zip, is unpacked by hand into a folder of
its own (docs/POOLS.md): strata(.exe), BUILD.json, LICENSE and NOTICE-qwen4.txt.  Its BUILD.json also has "shape", and
"verify_max_t" and "kqp_fix", which the server reads for several chats at once (terminal/serve/kqp_default.py).

SHA256.txt has a "<sha256> *<asset>" line per zip in the output folder, sorted by name.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMS = "SHA256.txt"
sys.path.insert(0, str(ROOT / "tools" / "packaging"))
import kqp_fix  # noqa: E402


def asset_name(platform: str, cuda_major: int) -> str:
    """setup.py's PREBUILT_ASSET (CUDA 13) / CUDA12_ASSET (CUDA 12) for this platform."""
    return f"strata-{platform}-x64" + ("-cuda12" if cuda_major == 12 else "") + ".zip"


def cache_values(build: Path) -> dict:
    """CMakeCache.txt's NAME:TYPE=value lines, by name."""
    out = {}
    for line in (build / "CMakeCache.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"([A-Za-z_][\w.\-]*):[A-Z]+=(.*)$", line)
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def cuda_version(build: Path) -> str:
    """The nvcc version a build folder was configured with, as major.minor (CMakeFiles/<v>/CMakeCUDACompiler.cmake)."""
    for f in sorted(build.glob("CMakeFiles/*/CMakeCUDACompiler.cmake")):
        m = re.search(r'set\(CMAKE_CUDA_COMPILER_VERSION "(\d+)\.(\d+)', f.read_text(encoding="utf-8"))
        if m:
            return f"{m.group(1)}.{m.group(2)}"
    sys.exit(f"{build}: no CMakeFiles/*/CMakeCUDACompiler.cmake - not a CUDA build folder")


def cuda_archs(value: str, where: Path) -> tuple[list[int], bool]:
    """CMAKE_CUDA_ARCHITECTURES -> (the archs with real code, whether PTX is in it).  "120" is both, "120-real" the
    code alone, "120-virtual" the PTX alone; "native" / "all" name no list a user's GPU can be checked against."""
    archs, ptx = set(), False
    for entry in [x for x in value.split(";") if x]:
        m = re.fullmatch(r"(\d+)[af]?(-real|-virtual)?", entry)
        if not m:
            sys.exit(f"{where}: CMAKE_CUDA_ARCHITECTURES={value}: a release names its archs ('{entry}' is not one)")
        if m.group(2) != "-virtual":
            archs.add(int(m.group(1)))
        if m.group(2) != "-real":
            ptx = True
    if not archs:
        sys.exit(f"{where}: CMAKE_CUDA_ARCHITECTURES={value} has no real code")
    return sorted(archs), ptx


def program(folder: Path, name: str) -> Path:
    """A build's program: in the folder itself (the engine), in its bin/ (tools/vision's RUNTIME_OUTPUT_DIRECTORY) or in
    its nemochonk/ (the engine's subfolder for strata-nemochonk)."""
    for p in (folder / name, folder / "bin" / name, folder / "nemochonk" / name):
        if p.is_file():
            return p
    sys.exit(f"{folder}: no {name} (in it, its bin/ or its nemochonk/)")


def link_version() -> str:
    return (ROOT / "LINK_VERSION").read_text(encoding="utf-8").strip()


def git_commit() -> str | None:
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(16 << 20)
            if not b:
                return h.hexdigest()
            h.update(b)


def write_sums(out: Path) -> Path:
    """SHA256.txt for every strata-*.zip in `out`, in the format of upstream's releases (sha256sum -b).  Lines already
    there for other files (the source archive and install scripts that release.yml adds) are kept after them."""
    zips = sorted(out.glob("strata-*.zip"), key=lambda p: p.name)
    if not zips:
        sys.exit(f"{out}: no strata-*.zip to list")
    sums = out / SUMS
    kept = [line for line in sums.read_text(encoding="ascii").splitlines(keepends=True)
            if not re.fullmatch(r"\S+ \*strata-.*\.zip\s*", line)] if sums.exists() else []
    sums.write_bytes("".join([*(f"{sha256(z)} *{z.name}\n" for z in zips), *kept]).encode("ascii"))
    return sums


def release_cache(build: Path, need: dict) -> dict:
    """cache_values of a build folder, refused unless it is a portable Release build with the values in `need`."""
    cache = cache_values(build)
    for k, v in {**need, "STRATA_PORTABLE": "ON", "CMAKE_BUILD_TYPE": "Release"}.items():
        if cache.get(k, "").upper() != v.upper():
            sys.exit(f"{build}: {k}={cache.get(k)!r}, a release needs {v}")
    return cache


def engine_version(engine: Path, cache: dict, link: str) -> str:
    """The engine version a build folder was configured with, refused unless `link` is a release of it."""
    version = cache.get("CMAKE_PROJECT_VERSION") or cache.get("strata_VERSION") or ""
    if not re.fullmatch(r"\d+(\.\d+)+", version):
        sys.exit(f"{engine}: no project version in CMakeCache.txt (CMAKE_PROJECT_VERSION={version!r})")
    m = re.fullmatch(r"(\d+(?:\.\d+)+)-(?:link|net)\.(\d+)", link)
    if not m or m.group(1) != version:
        sys.exit(f"LINK_VERSION is {link!r}: it must be <the engine's version>-net.<n> (or -link.<n>), "
                 f"the engine is {version}")
    return version


def strata_program(build: Path, name: str, version: str) -> Path:
    """The build folder's strata, refused unless it is the engine `version` (setup.py's stale_binary() reads the same
    line)."""
    exe = program(build, name)
    said = re.search(rb"engine=(\d+\.\d+\.\d+(?:\.\d+)?)\n", exe.read_bytes())
    if not said or said.group(1).decode() != version:
        sys.exit(f"{exe} says engine={said.group(1).decode() if said else '?'}, the build folder is {version}: "
                 "a stale binary")
    return exe


def write_zip(asset: Path, programs: list[Path], meta: dict, win: bool, texts: tuple[Path, ...] = ()) -> Path:
    """The zip `asset`: the programs, BUILD.json with `meta`, and the text files."""
    asset.parent.mkdir(parents=True, exist_ok=True)
    tmp = asset.with_name(asset.name + ".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in programs:
            info = zipfile.ZipInfo.from_file(f, f.name)
            info.compress_type = zipfile.ZIP_DEFLATED
            if not win:                          # unzip keeps the mode; setup.py chmods the two programs itself
                info.create_system = 3
                info.external_attr = 0o100755 << 16
            with open(f, "rb") as src, z.open(info, "w") as dst:
                while True:
                    b = src.read(16 << 20)
                    if not b:
                        break
                    dst.write(b)
        z.writestr("BUILD.json", json.dumps(meta))
        for t in texts:
            z.write(t, t.name)
    tmp.replace(asset)
    print(f"{asset.name}: {', '.join(f.name for f in programs)}, BUILD.json {json.dumps(meta)}")
    return asset


def pack_nemochonk(build: Path, out: Path, platform: str, link: str, commit: str | None) -> Path:
    """The zip of the NemoChonk GGUF engine."""
    win = platform == "windows"
    cache = release_cache(build, {"STRATA_ENABLE_CUDA": "ON", "STRATA_BUILD_NEMOCHONK": "ON"})
    version = engine_version(build, cache, link)
    cuda = cuda_version(build)
    if cuda.split(".")[0] != "13":
        sys.exit(f"{build}: built with CUDA {cuda}, the NemoChonk zip is a CUDA 13 one")
    archs, ptx = cuda_archs(cache.get("CMAKE_CUDA_ARCHITECTURES", ""), build)
    exe = program(build, "strata-nemochonk.exe" if win else "strata-nemochonk")
    if not re.search(re.escape(link.encode()) + rb"(?!\d)", exe.read_bytes()):
        sys.exit(f"{exe} does not hold the release {link}: a stale binary")
    meta = {"version": version, "link": link, "source": "release", "program": "strata-nemochonk", "models": "gguf",
            "archs": archs, "ptx": ptx, "cuda": cuda, "portable": True, **({"commit": commit} if commit else {})}
    return write_zip(out / f"strata-nemochonk-gguf-{platform}-x64.zip", [exe], meta, win,
                     (ROOT / "LICENSE", ROOT / "tools" / "packaging" / "nemochonk" / "NOTICE-nemochonk-gguf.txt"))


def pack_qwen4(build: Path, out: Path, platform: str, link: str, commit: str | None) -> Path:
    """The zip of the engine compiled for Qwen4-35B-A3B."""
    win = platform == "windows"
    cache = release_cache(build, {"STRATA_ENABLE_CUDA": "ON", "STRATA_GEOMETRY": "q4_lite", "STRATA_WINDOW_MAX_T": "128"})
    version = engine_version(build, cache, link)
    cuda = cuda_version(build)
    if cuda.split(".")[0] != "13":
        sys.exit(f"{build}: built with CUDA {cuda}, the Qwen 4 zip is a CUDA 13 one")
    archs, ptx = cuda_archs(cache.get("CMAKE_CUDA_ARCHITECTURES", ""), build)
    exe = strata_program(build, "strata.exe" if win else "strata", version)
    meta = {"version": version, "link": link, "source": "release", "shape": "q4_lite", "verify_max_t": 128,
            "kqp_fix": kqp_fix.level("cuda"), "archs": archs, "ptx": ptx, "cuda": cuda, "portable": True,
            **({"commit": commit} if commit else {})}
    return write_zip(out / f"strata-qwen4-{platform}-x64.zip", [exe], meta, win,
                     (ROOT / "LICENSE", ROOT / "tools" / "packaging" / "NOTICE-qwen4.txt"))


def pack(engine: Path, vision: Path, out: Path, platform: str, link: str, commit: str | None) -> Path:
    win = platform == "windows"
    exe, vexe = ("strata.exe", "strata-vision.exe") if win else ("strata", "strata-vision")
    ec = release_cache(engine, {"STRATA_ENABLE_CUDA": "ON"})
    vc = release_cache(vision, {"STRATA_VISION_CUDA": "ON"})
    version = engine_version(engine, ec, link)
    cuda, vcuda = cuda_version(engine), cuda_version(vision)
    if cuda != vcuda:
        sys.exit(f"the engine is built with CUDA {cuda}, the image encoder with {vcuda}: one toolkit per zip")
    archs, ptx = cuda_archs(ec.get("CMAKE_CUDA_ARCHITECTURES", ""), engine)
    varchs, _ = cuda_archs(vc.get("CMAKE_CUDA_ARCHITECTURES", ""), vision)
    files = [strata_program(engine, exe, version), program(vision, vexe)]
    major = int(cuda.split(".")[0])
    meta = {"version": version, "link": link, "source": "release", "archs": archs, "vision_archs": varchs,
            "ptx": ptx, "cuda": cuda, **({"toolkit": 12, "experimental": True} if major == 12 else {}),
            "vision": "gpu", "portable": True, **({"commit": commit} if commit else {})}
    return write_zip(out / asset_name(platform, major), files, meta, win)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", type=Path, help="the engine's CUDA build folder")
    ap.add_argument("--vision", type=Path, help="tools/vision's CUDA build folder")
    ap.add_argument("--nemochonk", type=Path, help="strata-nemochonk's CUDA build folder: its zip alone")
    ap.add_argument("--qwen4", type=Path, help="the CUDA build folder of the engine for Qwen4-35B-A3B: its zip alone")
    ap.add_argument("--out", type=Path, help="the folder the zip and SHA256.txt go to")
    ap.add_argument("--platform", choices=("windows", "linux"), default="windows" if os.name == "nt" else "linux",
                    help="whose programs these are (default: this machine's)")
    ap.add_argument("--link", help="Strata Link's release (default: the LINK_VERSION file)")
    ap.add_argument("--sums", type=Path, metavar="DIR", help="only write DIR/SHA256.txt for the zips in DIR")
    a = ap.parse_args()
    if a.sums:
        print(write_sums(a.sums).read_text(encoding="ascii"), end="")
        return 0
    if bool(a.nemochonk) != bool(a.qwen4) and a.out and not (a.engine or a.vision):
        pack_alone = pack_nemochonk if a.nemochonk else pack_qwen4
        pack_alone(a.nemochonk or a.qwen4, a.out, a.platform, a.link or link_version(), git_commit())
        print(write_sums(a.out).read_text(encoding="ascii"), end="")
        return 0
    if not (a.engine and a.vision and a.out) or a.nemochonk or a.qwen4:
        ap.error("--engine, --vision and --out are needed (or --nemochonk or --qwen4 and --out, or --sums DIR)")
    pack(a.engine, a.vision, a.out, a.platform, a.link or link_version(), git_commit())
    print(write_sums(a.out).read_text(encoding="ascii"), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
