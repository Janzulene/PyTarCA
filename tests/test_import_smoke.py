from __future__ import annotations

import importlib


def test_core_import_does_not_require_optional_modules():
    module = importlib.import_module("pytarca")
    assert module.__version__ == "0.2.0"
    assert callable(module.analyze)
    assert callable(module.calculate_tca)
