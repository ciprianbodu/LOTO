"""The local player should serve just the two public assets, independent of cwd."""
from pathlib import Path

from starlette.testclient import TestClient

import app_nicegui as frontend


def test_local_ambient_assets(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assets = Path(frontend.__file__).resolve().parent / "assets"
    # No lifespan context: starting the actual worker queue is unnecessary.
    browser = TestClient(frontend.app)
    try:
        script = browser.get("/loto-audio/control.js")
        music = browser.get("/loto-audio/ambient.mp3")
        assert script.status_code == music.status_code == 200
        assert script.content == (assets / "loto-ambient.js").read_bytes()
        assert music.content == (assets / "loto-ambient.mp3").read_bytes()
        assert "javascript" in script.headers["content-type"]
        assert music.headers["content-type"].startswith("audio/")
        assert len(music.content) > 10000
        assert "loto:completed" in frontend.SOUND_JS and "loto:completed" in script.text
        assert "/loto-audio/ambient.mp3" in script.text
    finally:
        browser.close()
