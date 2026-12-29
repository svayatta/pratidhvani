import json
import re

import numpy as np
import pytest
import soundfile as sf

from voiceclone import cli
from voiceclone.compare import QUESTION_TEXT, format_report, listening_results
from voiceclone.listen import QUESTION_SETS, write_listening_page


def bench_run(path, sentences, real_dir):
    path.mkdir(parents=True)
    takes = []
    for i, s in enumerate(sentences):
        for k in (0, 1):
            f = path / f"s{k}_{i}.wav"
            sf.write(f, np.zeros(800, np.float32), 16000)
            takes.append({"text": s, "seed": k, "path": str(f)})
    real = [{"text": "ನಿಜ", "path": str(p)} for p in sorted(real_dir.glob("*.wav"))]
    (path / "scores.json").write_text(json.dumps({"run": path.name, "spec_hash": "h", "takes": takes, "real": real}))
    return path


def test_page_is_blind_self_contained_and_scorable(tmp_path):
    real = tmp_path / "real"; real.mkdir()
    for i in range(3):
        sf.write(real / f"r{i}.wav", np.zeros(800, np.float32), 16000)
    sentences = [f"ವಾಕ್ಯ {i}" for i in range(6)]
    a, b = bench_run(tmp_path / "run_a", sentences, real), bench_run(tmp_path / "run_b", sentences, real)
    page, key_path = write_listening_page(a, b, tmp_path / "listen.html", check_every=4, log=lambda *x: None)
    html = page.read_text(encoding="utf-8")

    # nothing on the page says which take is which run
    for leak in ("run_a", "run_b", ".wav", str(tmp_path)):
        assert leak not in html
    assert not re.search(r"""src=["']https?:""", html)       # works offline
    key = json.loads(key_path.read_text(encoding="utf-8"))
    pairs = [t for t in key["trials"].values() if t["kind"] == "pair"]
    checks = [t for t in key["trials"].values() if t["kind"] == "check"]
    assert len(pairs) == 12 and len(checks) == 3
    assert all({t["1"], t["2"]} == {"A", "B"} for t in pairs)
    assert all("real" in (t["1"], t["2"]) for t in checks)
    assert html.count("data:audio/wav;base64,") == 2 * len(key["trials"])
    sides = {t["1"] for t in pairs}
    assert sides == {"A", "B"}                                 # A is not always on the same side

    # a listener who always picks run B and always spots the real clip
    picks = []
    for tid, t in key["trials"].items():
        want = "real" if t["kind"] == "check" else "B"
        side = "1" if t["1"] == want else "2"
        picks.append({"trial": tid, "voice": side, "natural": side})
    res = listening_results(key, [{"page_id": key["page_id"], "answers": picks}], a, b)
    assert res["questions"]["voice"]["b_win_rate"] == 1.0
    assert res["questions"]["voice"]["verdict"] == "B preferred"
    assert res["listeners"][0]["picked_real"]["voice"] == "3/3"


def _page_text(tmp_path, **kw):
    """The page's HTML with the embedded audio removed, so only its wording is left."""
    real = tmp_path / "real"; real.mkdir()
    sf.write(real / "r0.wav", np.zeros(800, np.float32), 16000)
    sentences = [f"ವಾಕ್ಯ {i}" for i in range(2)]
    a, b = bench_run(tmp_path / "run_a", sentences, real), bench_run(tmp_path / "run_b", sentences, real)
    page, _ = write_listening_page(a, b, tmp_path / "listen.html", log=lambda *x: None, **kw)
    return re.sub(r"data:audio/wav;base64,[A-Za-z0-9+/=]*", "", page.read_text(encoding="utf-8"))


def test_default_page_names_no_speaker_or_dialect(tmp_path):
    # a test for a woman, or for Hindi or Tamil, must not ask about a man speaking northern Kannada
    html = _page_text(tmp_path)
    assert not re.search(r"\bhim\b", html, re.I)
    assert "northern Kannada" not in html
    assert "this speaker" in html
    assert '"voice"' in html and '"natural"' in html    # the answer keys compare --answers scores


def test_kannada_question_set_keeps_the_kannada_wording(tmp_path):
    html = _page_text(tmp_path, questions="kn")
    for text in ("Which recording sounds more like him?", "Which sounds more like him?",
                 "Which sounds like natural northern Kannada?",
                 "ಯಾವುದು ಅವರ ಧ್ವನಿಯಂತೆ ಹೆಚ್ಚು ಕೇಳಿಸುತ್ತದೆ?",
                 "ಯಾವುದು ಸಹಜ ಉತ್ತರ ಕರ್ನಾಟಕದ ಕನ್ನಡದಂತೆ ಕೇಳಿಸುತ್ತದೆ?"):
        assert text in html


def _keys_per_set(tmp_path):
    """Both runs, and the key of a page built from them with each question set."""
    real = tmp_path / "real"; real.mkdir()
    a, b = (bench_run(tmp_path / f"run_{x}", ["ವಾಕ್ಯ"], real) for x in "ab")
    keys = {}
    for q in QUESTION_SETS:
        _, key_path = write_listening_page(a, b, tmp_path / f"{q}.html", log=lambda *x: None, questions=q)
        keys[q] = json.loads(key_path.read_text(encoding="utf-8"))
    return a, b, keys


def _report(key, a, b):
    ans = {"page_id": key["page_id"], "answers": [{"trial": t, "voice": "1", "natural": "1"} for t in key["trials"]]}
    return format_report({"run": "a"}, {"run": "b"}, {}, listening_results(key, [ans], a, b))


def test_report_names_the_questions_the_page_asked(tmp_path):
    a, b, keys = _keys_per_set(tmp_path)
    default = _report(keys["default"], a, b)
    assert "listening, sounds more like this speaker:" in default
    assert "listening, sounds more natural:" in default
    assert not re.search(r"\bhim\b", default) and "Kannada" not in default

    kn = _report(keys["kn"], a, b)
    assert "listening, sounds more like him:" in kn and "listening, natural northern Kannada:" in kn

    # a key from before question sets were recorded belongs to a page with the kn wording
    old = {k: v for k, v in keys["kn"].items() if k != "questions"}
    assert _report(old, a, b) == kn


def test_answers_to_different_question_sets_are_not_pooled(tmp_path):
    a, b, keys = _keys_per_set(tmp_path)
    assert keys["default"]["page_id"] != keys["kn"]["page_id"]
    with pytest.raises(ValueError, match="page"):
        listening_results(keys["default"], [{"page_id": keys["kn"]["page_id"], "answers": []}], a, b)


def test_every_question_set_has_report_wording():
    assert {s: {q[0] for q in v["questions"]} for s, v in QUESTION_SETS.items()} == \
           {s: set(v) for s, v in QUESTION_TEXT.items()}


def test_questions_with_rate_is_an_error(monkeypatch):
    monkeypatch.setattr("sys.argv", ["voiceclone", "listen-page", "a", "b", "--out", "x.html", "--rate", "--questions", "kn"])
    with pytest.raises(SystemExit, match="--questions"):
        cli.main()
