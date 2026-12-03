"""Where the demo/ scripts find the MetaL package.

MetaL/ sits in the repo root, next to demo/. Every demo/ script uses default_metal_root() as the default of --metal-root
(the flag still overrides it); the returned folder goes on sys.path, so `import MetaL` loads <root>/MetaL.

There is deliberately no fallback to a copy outside the repo: a check that passes must have run this repo's MetaL.
"""
from __future__ import annotations

import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # holds MetaL/, demo/ and results/
ENV = "METAL_ROOT"                                                     # e.g. METAL_ROOT=~/src python demo/ood_lab_qt.py


def has_metal(root: str) -> bool:
    """True if root/MetaL is an importable package."""
    return os.path.isfile(os.path.join(root, "MetaL", "__init__.py"))


def default_metal_root() -> str:
    """The folder that contains MetaL/ (it is put on sys.path): $METAL_ROOT if set, else the repo root. Never raises: it
    is evaluated as an argparse default, so an error here would also break an explicit --metal-root; a wrong root fails
    at `import MetaL` instead, with the path in the message."""
    env = os.environ.get(ENV)
    if env:
        return os.path.abspath(os.path.expanduser(env))
    return REPO
