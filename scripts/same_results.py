"""Compare result JSON while tolerating harmless cross-platform float noise."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any


def differences(left: Any, right: Any, path: str = "$", tolerance: float = 1e-9) -> list[str]:
    if isinstance(left, bool) or isinstance(right, bool):
        return [] if left == right and type(left) is type(right) else [path]
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if isinstance(left, int) and isinstance(right, int):
            return [] if left == right else [path]
        return [] if math.isclose(float(left), float(right), rel_tol=tolerance, abs_tol=0.0) else [path]
    if type(left) is not type(right):
        return [path]
    if isinstance(left, dict):
        out = []
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                out.append(f"{path}.{key}")
            else:
                out.extend(differences(left[key], right[key], f"{path}.{key}", tolerance))
        return out
    if isinstance(left, list):
        out = []
        if len(left) != len(right):
            out.append(f"{path}.length")
        for i, (a, b) in enumerate(zip(left, right)):
            out.extend(differences(a, b, f"{path}[{i}]", tolerance))
        return out
    return [] if left == right else [path]


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print(f"usage: {Path(sys.argv[0]).name} A B", file=sys.stderr)
        return 2
    left = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    right = json.loads(Path(args[1]).read_text(encoding="utf-8"))
    paths = differences(left, right)
    if paths:
        print("different numbers or structure:")
        print("\n".join(paths))
        return 1
    print("numbers reproduced")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
