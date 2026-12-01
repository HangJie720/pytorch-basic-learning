"""Smoke: which core packages import, and which topic dirs to read next."""
from __future__ import annotations

import importlib

PACKAGES = ("torch", "torch._C")

# Sibling topic directories in this repo.
TOPICS = (
    "tensor",
    "autograd",
    "nn",
    "c10_aten",
    "compile",
    "export",
    "cuda",
    "allocator",
    "cudagraph",
    "distributed",
)


def main() -> None:
    ok = True
    for name in PACKAGES:
        try:
            mod = importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"MISSING: {name} ({type(exc).__name__}: {exc})")
            continue
        print(f"OK: {name} file={getattr(mod, '__file__', None)}")
    print("related topic dirs:")
    for topic in TOPICS:
        print(f"  {topic}/")
    if ok:
        print("PASS: import map")


if __name__ == "__main__":
    main()
