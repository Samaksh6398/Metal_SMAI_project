"""Simulator adapters. get_adapter('aerialgym' | 'isaac' | 'module:function', cfg, B).
(The analytical-oracle adapter of metal_deploy needs the frozen experiments, which are not on this machine; it was
removed from model_v9 on 2026-10-27 -- metal_deploy keeps it.)"""
import importlib
import os


def get_adapter(name, cfg, B, **kw):
    if name == "aerialgym":
        from .aerialgym_adapter import make_adapter
        return make_adapter(cfg, B, **kw)
    if name == "isaac":
        spec = os.environ.get("METAL_ISAAC_FACTORY")
        if not spec:
            raise RuntimeError("set METAL_ISAAC_FACTORY=module:function returning a completed IsaacAdapter(cfg, B)")
        name = spec
    mod, fn = name.split(":")
    return getattr(importlib.import_module(mod), fn)(cfg, B, **kw)
