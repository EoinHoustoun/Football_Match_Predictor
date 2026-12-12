from datetime import datetime, timezone

import fpl_snapshot as S

BOOT = {"teams": [{"id": 1, "short_name": "ARS"}],
        "elements": [
            {"id": 5, "web_name": "Gabriel", "team": 1, "element_type": 2, "status": "a",
             "chance_of_playing_this_round": None, "chance_of_playing_next_round": None,
             "news": "", "news_added": None, "minutes": 1260, "starts": 14},
            {"id": 7, "web_name": "Saka", "team": 1, "element_type": 3, "status": "i",
             "chance_of_playing_this_round": 0, "chance_of_playing_next_round": 0,
             "news": "Quad injury", "news_added": "2026-10-21T10:00:00Z",
             "minutes": 600, "starts": 7}]}
NOW = datetime(2026, 12, 11, 18, 0, tzinfo=timezone.utc)


def test_saves_once_per_day(tmp_path):
    calls = []

    def fetch(timeout):
        calls.append(timeout)
        return BOOT

    r1 = S.take_daily_snapshot(tmp_path, NOW, fetch)
    r2 = S.take_daily_snapshot(tmp_path, NOW, fetch)
    assert r1["status"] == "saved" and r1["players"] == 2 and r1["flagged"] == 1
    assert r2["status"] == "exists"
    assert len(calls) == 1
    text = (tmp_path / "fpl_availability_2026-12-11.csv").read_text()
    assert "Saka,ARS,3,i,0,0,Quad injury" in text


def test_never_raises_on_network_error(tmp_path):
    def boom(timeout):
        raise OSError("offline")

    r = S.take_daily_snapshot(tmp_path, NOW, boom)
    assert r["status"] == "error" and "offline" in r["error"]
    assert not list(tmp_path.iterdir())          # no partial file left behind


def test_empty_response_is_an_error(tmp_path):
    r = S.take_daily_snapshot(tmp_path, NOW, lambda t: {"elements": []})
    assert r["status"] == "error"


def test_fetch_verifies_certificates_with_certifi(monkeypatch, tmp_path):
    """The launchd runner's Python 3.9 points at a CA file that does not exist
    (12 Dec 2026: CERTIFICATE_VERIFY_FAILED), so _fetch must bring its own list."""
    import io
    import json
    import ssl

    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "missing.pem"))
    monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path / "missing"))
    assert ssl.create_default_context().get_ca_certs() == []   # the runner's situation
    seen = {}

    def urlopen(req, timeout, context=None):
        seen["context"] = context
        return io.BytesIO(json.dumps(BOOT).encode())

    monkeypatch.setattr(S.urllib.request, "urlopen", urlopen)
    assert S._fetch(5) == BOOT
    ctx = seen["context"]
    assert len(ctx.get_ca_certs()) > 50
    assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname
