#!/usr/bin/env python3
"""Show the ORDER in which our own files and functions run during a pytest run.

  python scripts/trace_tests.py                                   # a small default test
  python scripts/trace_tests.py tests/test_accuracy.py -k silent  # any pytest arguments
  python scripts/trace_tests.py tests/test_judge_drift_metrics.py::test_gate_blocks_the_degraded_model --depth 5

Only functions defined in app/, evalkit/, tests/ and run_evals.py are shown (not pytest or library internals).
A function that is called many times (for example the agent steps for 33 documents) is printed its first
SHOW times and then only counted, so the output stays readable.
"""
import argparse
import collections
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import pytest  # noqa: E402

WATCH = ("app", "evalkit", "tests", "run_evals.py")
SKIP_NAMES = {"<genexpr>", "<listcomp>", "<dictcomp>", "<setcomp>", "<lambda>", "<module>", "__init__", "__repr__", "__eq__", "__hash__"}


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--depth", type=int, default=4, help="how many levels of nested calls to show (default 4)")
    ap.add_argument("--show", type=int, default=2, help="print the first N calls of each function (default 2)")
    ap.add_argument("-h", "--help", action="store_true")
    ours, pytest_args = ap.parse_known_args()
    if ours.help:
        print(__doc__)
        return 0
    pytest_args = pytest_args or ["tests/test_accuracy.py", "-k", "no_silent_errors"]

    lines, counts, depth = [], collections.Counter(), [0]
    mine = {}  # code object -> (relative path, label) for files we care about

    def info(code):
        if code in mine:
            return mine[code]
        res = None
        try:
            rel = pathlib.Path(code.co_filename).resolve().relative_to(ROOT)
            if rel.parts[0] in WATCH and code.co_name not in SKIP_NAMES:
                res = rel.as_posix()
        except ValueError:
            pass
        mine[code] = res
        return res

    def prof(frame, event, arg):
        if event not in ("call", "return"):
            return
        rel = info(frame.f_code)
        if not rel:
            return
        if event == "return":
            depth[0] -= 1
            return
        d = depth[0]
        depth[0] += 1
        owner = frame.f_locals.get("self")
        label = f"{type(owner).__name__}.{frame.f_code.co_name}" if owner is not None else frame.f_code.co_name
        key = (rel, label)
        counts[key] += 1
        if d < ours.depth and counts[key] <= ours.show:
            lines.append(f"{'  ' * d}{rel}:{frame.f_code.co_firstlineno}  {label}()")

    sys.setprofile(prof)
    try:
        code = pytest.main(["-q", "-p", "no:cacheprovider", "-W", "ignore", *pytest_args])
    finally:
        sys.setprofile(None)

    print("\n=== ORDER OF EXECUTION (our files only) ===")
    print("\n".join(lines))
    many = [(k, n) for k, n in counts.items() if n > ours.show]
    if many:
        print(f"\n=== called many times (only the first {ours.show} were listed above) ===")
        for (rel, label), n in sorted(many, key=lambda kv: -kv[1])[:15]:
            print(f"  {n:6d} x  {rel}  {label}()")
    return int(code)


if __name__ == "__main__":
    sys.exit(main())
