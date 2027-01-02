"""Importlib loader for sibling ``plugins/knowledge-shelf`` modules without mutating ``sys.path``."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

KNOWLEDGE_SHELF_DIR = Path(__file__).resolve().parent.parent / "knowledge-shelf"


def load_knowledge_shelf_modules() -> tuple[Any, Any, Any]:
    """Load ``okf``, ``search``, and ``select`` from ``plugins/knowledge-shelf``.

    Returns ``(okf, search, select)``.
    """
    pkg_name = "knowledge_shelf"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(KNOWLEDGE_SHELF_DIR)]  # type: ignore[attr-defined]
        sys.modules[pkg_name] = pkg

    adapters_name = f"{pkg_name}.adapters"
    if adapters_name not in sys.modules:
        adapters_pkg = types.ModuleType(adapters_name)
        adapters_pkg.__path__ = [str(KNOWLEDGE_SHELF_DIR / "adapters")]  # type: ignore[attr-defined]
        sys.modules[adapters_name] = adapters_pkg

    targets = [
        (f"{pkg_name}.adapters.okf", "adapters/okf.py"),
        (f"{pkg_name}.search", "search.py"),
        (f"{pkg_name}.select", "select.py"),
    ]
    loaded: list[Any] = []
    for mod_name, rel_path in targets:
        existing = sys.modules.get(mod_name)
        if existing is not None:
            loaded.append(existing)
            continue
        mod_path = KNOWLEDGE_SHELF_DIR / rel_path
        spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load module {mod_name} from {mod_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        loaded.append(mod)

    return loaded[0], loaded[1], loaded[2]


def load_cognitive_circuit_modules() -> tuple[Any, Any, Any]:
    """Load ``wait_switch``, ``broker``, and ``failures`` from ``plugins/knowledge-shelf``.

    Returns ``(wait_switch, broker, failures)``.
    """
    pkg_name = "knowledge_shelf"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(KNOWLEDGE_SHELF_DIR)]  # type: ignore[attr-defined]
        sys.modules[pkg_name] = pkg

    targets = [
        (f"{pkg_name}.wait_switch", "wait_switch.py"),
        (f"{pkg_name}.broker", "broker.py"),
        (f"{pkg_name}.failures", "failures.py"),
    ]
    loaded: list[Any] = []
    for mod_name, rel_path in targets:
        existing = sys.modules.get(mod_name)
        if existing is not None:
            loaded.append(existing)
            continue
        mod_path = KNOWLEDGE_SHELF_DIR / rel_path
        spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load module {mod_name} from {mod_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        loaded.append(mod)

    return loaded[0], loaded[1], loaded[2]
