#!/usr/bin/env python3
"""Dump human-readable disassembly + structure for every frozen reference .pyc.

Run with the SAME interpreter that produced the bytecode (CPython 3.14):

    ./.venv/bin/python recovery/dump_disasm.py

Writes recovery/reference_disasm/<module>.dis.txt — one file per module,
containing the module/function docstrings, signatures, annotations, constants
and a full `dis` listing. This is the reconstruction target for the recovery
task: the rebuilt .py must compile to bytecode whose disassembly matches.
"""
from __future__ import annotations

import dis
import io
import marshal
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Two collision-free reference dirs -> mirrored disasm subdirs (analyse_track /
# batch_analyse exist as both a package module and a script wrapper).
REF_DIRS = {
    "pkg": HERE / "reference_pyc_pkg",
    "scripts": HERE / "reference_pyc_scripts",
}
OUT = HERE / "reference_disasm"
OUT.mkdir(exist_ok=True)


def load_code(pyc: Path):
    data = pyc.read_bytes()
    # CPython .pyc header is 16 bytes for 3.7+ (magic, flags, mtime/hash, size)
    return marshal.loads(data[16:])


def describe(code, depth=0, out=None):
    pad = "  " * depth
    out.write(f"{pad}# code object: {code.co_name}\n")
    if code.co_consts and isinstance(code.co_consts[0], str):
        out.write(f"{pad}# docstring: {code.co_consts[0]!r}\n")
    out.write(f"{pad}# argcount={code.co_argcount} "
              f"posonly={code.co_posonlyargcount} kwonly={code.co_kwonlyargcount}\n")
    out.write(f"{pad}# varnames={code.co_varnames}\n")
    out.write(f"{pad}# names={code.co_names}\n")
    consts = [c for c in code.co_consts if not hasattr(c, "co_code")]
    out.write(f"{pad}# literal consts={consts!r}\n")
    out.write("\n")
    # recurse into nested code objects (functions, comprehensions, classes)
    for c in code.co_consts:
        if hasattr(c, "co_code"):
            describe(c, depth + 1, out)


def main() -> int:
    if sys.version_info[:2] != (3, 14):
        print(f"WARNING: running {sys.version.split()[0]}, reference is 3.14; "
              "disassembly may differ.", file=sys.stderr)
    for kind, ref_dir in REF_DIRS.items():
        out_sub = OUT / kind
        out_sub.mkdir(exist_ok=True)
        for pyc in sorted(ref_dir.glob("*.cpython-314.pyc")):
            mod = pyc.name.split(".")[0]
            code = load_code(pyc)
            buf = io.StringIO()
            buf.write(f"# === {kind}/{mod} === (from {pyc.name})\n\n")
            buf.write("## STRUCTURE\n")
            describe(code, 0, buf)
            buf.write("\n## FULL DISASSEMBLY\n")
            dis.dis(code, file=buf, depth=None)
            (out_sub / f"{mod}.dis.txt").write_text(buf.getvalue())
            print(f"wrote {kind}/{mod}.dis.txt ({len(buf.getvalue())} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
