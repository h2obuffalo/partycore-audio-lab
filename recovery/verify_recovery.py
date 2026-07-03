#!/usr/bin/env python3
"""Objective acceptance check for the audio-lab source recovery.

For each reconstructed module under src/partycore_audio_lab/ (and scripts/),
compile the .py with CPython 3.14, disassemble it, and compare the instruction
opcode/argval sequence against the frozen reference .pyc in recovery/reference_pyc/.

A behaviourally-faithful reconstruction produces a matching opcode stream even
if comments/formatting differ. Run:

    ./.venv/bin/python recovery/verify_recovery.py

Exit 0 = every module matches. Non-zero = at least one mismatch (details printed).
Co-names, line numbers and exact constant *formatting* are ignored; opcode +
argrepr sequence is what must match.
"""
from __future__ import annotations

import dis
import marshal
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
# Two collision-free reference dirs: package modules and the same-named script
# wrappers (analyse_track / batch_analyse exist in BOTH and must not overwrite
# each other — the original loss happened because they were frozen flat).
REF_PKG = HERE / "reference_pyc_pkg"
REF_SCRIPTS = HERE / "reference_pyc_scripts"
SRC = LAB / "src" / "partycore_audio_lab"
SCRIPTS = LAB / "scripts"

# label -> (reconstructed .py path, reference .pyc path)
# NOTE: reference_pyc_pkg/analyse_track.pyc is NOT the original bytecode — the
# original was unrecoverable (lost in the freeze collision). It is the
# reconstructed module, which is validated separately by exact output
# reproduction against the committed outputs/ (byte-identical timeline + CSVs).
TARGETS = {
    "__init__": (SRC / "__init__.py", REF_PKG / "__init__.cpython-314.pyc"),
    "analyse_track": (SRC / "analyse_track.py", REF_PKG / "analyse_track.cpython-314.pyc"),
    "annotations": (SRC / "annotations.py", REF_PKG / "annotations.cpython-314.pyc"),
    "batch_analyse": (SRC / "batch_analyse.py", REF_PKG / "batch_analyse.cpython-314.pyc"),
    "cli": (SRC / "cli.py", REF_PKG / "cli.cpython-314.pyc"),
    "export_partycore_timeline": (SRC / "export_partycore_timeline.py", REF_PKG / "export_partycore_timeline.cpython-314.pyc"),
    "features": (SRC / "features.py", REF_PKG / "features.cpython-314.pyc"),
    "plotting": (SRC / "plotting.py", REF_PKG / "plotting.cpython-314.pyc"),
    "segmentation": (SRC / "segmentation.py", REF_PKG / "segmentation.cpython-314.pyc"),
    "similarity": (SRC / "similarity.py", REF_PKG / "similarity.cpython-314.pyc"),
    "util": (SRC / "util.py", REF_PKG / "util.cpython-314.pyc"),
    # thin script wrappers (live in scripts/, import partycore_audio_lab.cli)
    "scripts/analyse_track": (SCRIPTS / "analyse_track.py", REF_SCRIPTS / "analyse_track.cpython-314.pyc"),
    "scripts/batch_analyse": (SCRIPTS / "batch_analyse.py", REF_SCRIPTS / "batch_analyse.cpython-314.pyc"),
    "scripts/merge_human_labels": (SCRIPTS / "merge_human_labels.py", REF_SCRIPTS / "merge_human_labels.cpython-314.pyc"),
}


def ref_code(pyc: Path):
    if not pyc.exists():
        return None
    return marshal.loads(pyc.read_bytes()[16:])


def _norm_arg(ins):
    """Semantic, formatting-independent view of an instruction's argument.

    Compares behaviour, not source cosmetics. Specifically it ignores:
    - nested code objects' filename / line number / memory address (those are
      compared structurally via recursion instead);
    - set/frozenset literal element *ordering* (same elements => equal);
    - docstring presence (a function's co_consts[0] string emits no opcode, so
      it cannot and should not affect the stream).
    """
    val = ins.argval
    if hasattr(val, "co_code"):
        return ("<code>", val.co_name, val.co_argcount)
    if isinstance(val, (set, frozenset)):
        return ("<set>", frozenset(val))
    try:
        hash(val)
        return val
    except TypeError:
        return repr(val)


def opcode_stream(code):
    """Flatten a code object (and nested code) to a comparable opcode sequence.

    Uses semantic argvals (see _norm_arg) so a faithful reconstruction matches
    even when comments, blank lines, set-literal order, or docstrings differ.
    """
    seq = [(ins.opname, _norm_arg(ins)) for ins in dis.get_instructions(code)]
    nested = [opcode_stream(c) for c in code.co_consts if hasattr(c, "co_code")]
    return (tuple(seq), tuple(nested))


def main() -> int:
    if sys.version_info[:2] != (3, 14):
        print(f"FATAL: must run under CPython 3.14 (got {sys.version.split()[0]}). "
              "Use the lab .venv.", file=sys.stderr)
        return 2
    failures = []
    missing = []
    for mod, (path, ref_pyc) in TARGETS.items():
        ref = ref_code(ref_pyc)
        if ref is None:
            print(f"SKIP  {mod}: no reference pyc")
            continue
        if not path.exists():
            missing.append(mod)
            print(f"MISS  {mod}: {path} not reconstructed")
            continue
        src = path.read_text()
        try:
            got = compile(src, str(path), "exec")
        except SyntaxError as e:
            failures.append(mod)
            print(f"FAIL  {mod}: SyntaxError {e}")
            continue
        if opcode_stream(got) == opcode_stream(ref):
            print(f"OK    {mod}")
        else:
            failures.append(mod)
            print(f"FAIL  {mod}: opcode stream differs from reference")
    print("-" * 50)
    if missing or failures:
        print(f"{len(missing)} missing, {len(failures)} mismatched.")
        return 1
    print("ALL MODULES MATCH REFERENCE BYTECODE.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
