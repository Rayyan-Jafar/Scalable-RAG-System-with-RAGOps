"""Test helpers.

Every service's code lives in a package called ``app`` (that is what each container runs).
To test several services in one pytest session we load each service package under a unique
alias (``ingestion_app``, ``generation_app`` ...), which keeps their relative imports working.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "services" / "common"))
sys.path.insert(0, str(ROOT / "evaluation"))


def load_service(service: str):
    alias = f"{service}_app"
    if alias in sys.modules:
        return sys.modules[alias]
    pkg_dir = ROOT / "services" / service / "app"
    spec = importlib.util.spec_from_file_location(alias, pkg_dir / "__init__.py",
                                                  submodule_search_locations=[str(pkg_dir)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


def service_module(service: str, name: str):
    load_service(service)
    return importlib.import_module(f"{service}_app.{name}")
