"""Verifică trecerea la backendul JSON corectat, inclusiv după actualizarea surselor."""

import importlib.metadata
from pathlib import Path

import pytest

import runtime_version
import verify_imports


@pytest.mark.parametrize("old", ["4.0.0", "4.1.0", "4.2.0rc1"])
def test_unsafe_ui_cannot_be_started(monkeypatch, old):
    monkeypatch.setattr(importlib.metadata, "version", lambda name: old)
    with pytest.raises(RuntimeError, match="GHSA-v8r2-w4jh-4x2g"):
        runtime_version.require_ui_version()
    ok, _, message = verify_imports.try_import("nicegui")
    assert not ok and "ACTUALIZARI.bat" in message


def test_ui_json_roundtrip_without_legacy_backend(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "orjson", None)
    runtime_version.require_ui_version()
    from nicegui import json

    data = {"joc": "6/49", "variantă": [1, 7, 23, 24, 31, 49]}
    assert json.loads(json.dumps(data)) == data


def test_update_removes_orphaned_orjson_from_application_venv():
    root = Path(__file__).resolve().parents[1]
    script = (root / "ACTUALIZARI.bat").read_text(encoding="utf-8")
    assert (
        script.index("-r requirements_base.txt")
        < script.index("--require-virtualenv uninstall -y orjson")
        < script.index("-m pip check", script.index("-r requirements_base.txt"))
    )
