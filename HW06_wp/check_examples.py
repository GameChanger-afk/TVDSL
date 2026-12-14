"""Run finite example checks against the Funny functions in programs.funny."""

import math
import sys
from pathlib import Path
from typing import Dict, Iterable, Tuple


ROOT = Path(__file__).resolve().parents[1]
IR_DIR = ROOT / "HW04_ir_opt"
SOURCE = Path(__file__).with_name("programs.funny")

sys.path.insert(0, str(IR_DIR))

from funny_ir import compile_text, execute_ir  # noqa: E402


Example = Tuple[Dict[str, int], int]


def main() -> int:
    source = SOURCE.read_text(encoding="utf-8")
    compiled, errors = compile_text(source, set())
    if errors:
        raise RuntimeError("Could not compile programs.funny:\n{}".format("\n".join(errors)))

    functions = {item["name"]: item["ir0"] for item in compiled}
    checks = [
        (
            "sum_to_n",
            [({"n": n}, n * (n - 1) // 2) for n in (0, 1, 2, 5, 10, 25)],
        ),
        (
            "absolute",
            [({"x": x}, abs(x)) for x in (-100, -7, -1, 0, 1, 9, 100)],
        ),
        (
            "maximum",
            [
                ({"a": a, "b": b}, max(a, b))
                for a, b in ((-9, -3), (8, 2), (2, 8), (5, 5), (0, -1), (-1, 0))
            ],
        ),
        (
            "gcd",
            [
                ({"a": a, "b": b}, math.gcd(a, b))
                for a, b in ((1, 1), (12, 8), (21, 14), (1071, 462), (35, 64))
            ],
        ),
    ]

    failures = []
    total = 0
    for name, examples in checks:
        if name not in functions:
            failures.append("{} is missing from programs.funny".format(name))
            continue
        failures_before = len(failures)
        for arguments, expected in examples:
            total += 1
            actual = execute_ir(functions[name], arguments)[0]
            if actual != expected:
                failures.append(
                    "{}{}: expected {}, got {}".format(
                        name, arguments, expected, actual
                    )
                )
        if len(failures) == failures_before:
            print("PASS {} ({} examples)".format(name, len(examples)))

    if failures:
        for failure in failures:
            print("FAIL {}".format(failure), file=sys.stderr)
        return 1

    print("All {} example checks passed.".format(total))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
