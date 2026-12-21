"""Die App läuft ohne Fehler in allen Einstellungen; Permalink und Schnellstarts wirken."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import adl_constants as C

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _app(**query):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    for k, v in query.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _texte(at):
    return " ".join(x.value for art in ("success", "info", "warning", "error", "caption", "markdown") for x in getattr(at, art))


def test_voreinstellung():
    at = _app()
    assert at.number_input(key="welt_input").value == C.DEFAULT_WELT
    assert at.radio(key="q0_radio").value == C.DEFAULT_Q0
    assert any("Überschätzung +97," in w.value or "Überschätzung +98," in w.value for w in at.warning)
    assert any("laufen die Werte hier davon" in e.value for e in at.error)
    assert any("Offline-Reinforcement-Learning" in c.value for c in at.caption)


@pytest.mark.slow
@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jeder_schnellstart(name):
    at = _app()
    at.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    q = C.PRESETS[name]
    assert at.number_input(key="welt_input").value == q["welt"]
    assert at.selectbox(key="art_select").value == q["art"]
    assert at.select_slider(key="n_select").value == q["n"]
    assert at.radio(key="q0_radio").value == q.get("q0", C.DEFAULT_Q0)                # nur „Rest trotz Pessimist“ setzt den Startwert
    assert at.radio(key="bel_radio").value == q.get("bel", C.DEFAULT_BEL)


@pytest.mark.slow
@pytest.mark.parametrize("bel", list(C.BEL_NAMEN))
@pytest.mark.parametrize("q0", list(C.Q0_WERTE))
def test_jeder_startwert_je_belohnung(bel, q0):
    at = _app(bel=bel, q0=f"{q0:g}", n="2000")
    assert at.radio(key="q0_radio").value == q0 and at.radio(key="bel_radio").value == bel


@pytest.mark.slow
@pytest.mark.parametrize("p", list(C.P_WERTE))
@pytest.mark.parametrize("art", list(C.ARTEN))
def test_alle_datenarten_und_rutschwerte(art, p):
    _app(art=art, p=str(p), n="500", welt="0", dseed="99999")


@pytest.mark.slow
@pytest.mark.parametrize("tau", [3, 50])
def test_andere_beschraenkung(tau):
    at = _app(tau=str(tau), n="1000")
    assert at.select_slider(key="tau_select").value == tau
    assert f"τ = {tau}" in _texte(at)


@pytest.mark.slow
def test_andere_naeherung_und_kurzer_lauf():
    at = _app(merkmale="onehot+pos", k="1")
    assert at.radio(key="merkmal_radio").value == "onehot+pos" and at.slider(key="k_slider").value == 1


@pytest.mark.slow
def test_permalink_wird_begrenzt_und_unlesbares_ignoriert():
    at = _app(welt="123456789", n="12345", p="0.14", tau="4", k="0", art="niemand", q0="nan")
    assert at.number_input(key="welt_input").value == C.SEED_MAX
    assert at.select_slider(key="n_select").value == 10000
    assert at.select_slider(key="p_select").value == 0.1
    assert at.select_slider(key="tau_select").value == 3
    assert at.slider(key="k_slider").value == 1
    assert at.selectbox(key="art_select").value == C.DEFAULT_ART
    assert at.radio(key="q0_radio").value == C.DEFAULT_Q0


@pytest.mark.slow
def test_zufallsknopf_waehlt_eine_welt():
    at = _app()
    at.button(key="wuerfeln").click().run()
    assert not at.exception
    assert C.SEED_MIN <= at.number_input(key="welt_input").value <= C.SEED_MAX
