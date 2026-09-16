"""Program DB package (spec §6). Named `pdb` per the spec layout.

This regular package shadows the stdlib debugger for in-workspace imports
(`python -m pdb.cli`). Tooling that expects the debugger (pytest) gets it
back via module-level __getattr__ delegation.
"""

from __future__ import annotations


def __getattr__(name: str):
    import importlib.util
    import sysconfig

    stdlib_pdb = sysconfig.get_path("stdlib") + "/pdb.py"
    spec = importlib.util.spec_from_file_location("_stdlib_pdb", stdlib_pdb)
    if spec is None or spec.loader is None:
        raise AttributeError(name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, name)
