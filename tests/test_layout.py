"""Layout: fester Kopf, Schnellstart oben in der Seitenleiste, jeder Regler steht in SETTING_SPECS, höchstens zwei Regler je Bild."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import adl_constants as C
import adl_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "multiselect", "radio", "toggle", "checkbox", "text_input")


@pytest.fixture(scope="module")
def app():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_titel_steht_im_festen_kopf(app):
    assert "st-key-kopf" in " ".join(h.proto.body for h in app.get("html"))
    assert app.title[0].value


def test_schnellstart_steht_oben_in_der_seitenleiste(app):
    knoepfe = [b.key for b in app.sidebar.button]
    assert knoepfe[: len(C.PRESETS)] == [f"preset_{n}" for n in C.PRESETS]
    assert [h.value for h in app.sidebar.header] == ["🎯 Schnellstart", "⚙️ Einstellungen"]


def test_jeder_regler_steht_in_setting_specs(app):
    schluessel = {w.key for art in REGLER_ARTEN for w in getattr(app, art) if w.key}
    assert schluessel == set(P.SETTING_SPECS), sorted(schluessel ^ set(P.SETTING_SPECS))


def test_hoechstens_zwei_regler_je_reiter(app):
    erwartet = [{"q0_radio", "bel_radio"}, {"tau_select"}, {"merkmal_radio", "k_slider"}]
    for reiter, soll in zip(app.tabs, erwartet):
        gefunden = {w.key for art in REGLER_ARTEN for w in getattr(reiter, art) if w.key}
        assert gefunden == soll
