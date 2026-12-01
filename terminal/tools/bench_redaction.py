"""The redactor of tools/strata_bench.py in a module of its own, so that the server's result file (serve/pool_bench.py)
can use it without the benchmark tools.  It takes this machine's folders, user and host names, IP addresses and the
API key out of a text.
"""
from __future__ import annotations

import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None

import getpass
import platform
import re
import socket
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def usable_key(value) -> str:
    """An API key as a client may send it: "" for nothing, blanks, or "none" in any case (the server's word for no key, #4483)."""
    if isinstance(value, (list, tuple)):                # a config may list several keys: the first one is the client's
        value = value[0] if value else None
    text = "" if value is None else str(value).strip()
    return "" if text.lower() == "none" else text


def redactor(extra: list[str] = (), key: str = "", root: Path = ROOT):
    """-> f(text) -> text with this machine's home folders, user and host names, the Strata folder (`root`), IP
    addresses and the API key replaced.  Applied to everything that is written or printed from the server's or the
    machine's own text."""
    subs: list[tuple[re.Pattern, str, int]] = []

    def add(value, label, word=False, exact=False):
        if value and len(str(value)) >= 4:
            v = str(value)
            for form in sorted({v, v.replace("\\", "/"), v.replace("/", "\\")}, key=len, reverse=True):
                pat = re.escape(form)
                subs.append((re.compile(r"(?<![\w-])" + pat + r"(?![\w-])" if word else pat, 0 if exact else re.I), label, len(form)))

    add(root, "<strata>")
    add(Path.home(), "<home>")
    add(tempfile.gettempdir(), "<tmp>")
    try:
        add(getpass.getuser(), "<user>", True)
    except Exception:                                   # noqa: BLE001
        pass
    add(socket.gethostname(), "<host>", True)
    add(platform.node(), "<host>", True)
    for x in extra:
        add(x, "<private>", True)
    add(usable_key(key), "<key>", word=True, exact=True)
    subs.sort(key=lambda s: -s[2])      # by the text that is replaced: the word wrappers would make a short user name outrank the folder holding it
    path_user = re.compile(r"(?i)([A-Za-z]:)?([\\/])(Users|home)([\\/])(?!<)[^\\/\s\"':;,]+")
    ip4 = re.compile(r"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])|169\.254)\.\d{1,3}\.\d{1,3}\b")
    bearer = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}")

    def f(text):
        if not isinstance(text, str):
            return text
        for pat, label, _ in subs:
            text = pat.sub(label, text)
        text = path_user.sub(lambda m: f"{m.group(1) or ''}{m.group(2)}{m.group(3)}{m.group(4)}<user>", text)
        text = bearer.sub(r"\1<key>", text)
        return ip4.sub("<ip>", text)
    return f
