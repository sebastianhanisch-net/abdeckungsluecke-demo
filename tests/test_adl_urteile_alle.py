"""Die Urteilstexte passen zur angezeigten Zahl: über das Raster aller Datenarten, Mengen und Rutschwerte (zwei Welten), alle Startwerte, Belohnungen,
alle τ, beide Merkmalssätze und ausgewählte k."""

import re

import numpy as np
import pytest

import adl_constants as C
import adl_evaluation as E


def _pruefe_ueberschaetzung(lauf):
    konv = lauf["konv"]
    art, text = E.verdict_ueberschaetzung(konv)
    if konv > 1.0:
        assert art == "warning" and "mehr Ertrag" in text and f"Überschätzung {E.mit_vorzeichen(konv)}" in text
    elif konv < -1.0:
        assert art == "info" and "weniger Ertrag" in text and E.mit_vorzeichen(konv) in text
    else:
        assert art == "success" and E.mit_vorzeichen(konv) in text

    art, text = E.verdict_saettigung(lauf["ueb"], konv)
    abweichung = np.abs(lauf["ueb"][49:] - konv).max()
    assert (art == "success") == bool(abweichung <= 0.05)
    assert E.mit_vorzeichen(konv) in text
    if art == "info":
        assert E.zahl(abweichung) in text
        ende = abs(lauf["ueb"][-1] - konv)
        assert (f"fehlen noch {E.zahl(ende)}" in text) == bool(ende > 0.05)


def _pruefe_tau(welt, tau, gap_t, gap_bq0, pi):
    art, text = E.verdict_tau(tau, gap_t, gap_bq0)
    assert f"gap {E.zahl(gap_t)} mit τ = {tau}" in text or f"τ = {tau} hilft, löst" in text
    assert E.zahl(gap_t) in text and E.zahl(gap_bq0) in text
    if "fast optimal" in text:
        assert gap_t < 0.05
    if "hilft, löst" in text:
        assert gap_t >= 0.05 and gap_t < gap_bq0
    if "schadet" in text:
        assert gap_t > gap_bq0
    if "hilft τ" in text and "nicht" in text:
        assert gap_t >= 0.05 and abs(gap_t - gap_bq0) <= 0.05
    # eine gewählte Richtung mit weniger als τ Belegen kommt nur vor, wenn auch jede ausreichend belegte Richtung der Zelle bei −100 steht
    inst, M = welt.inst["A"], welt.M["A"]
    from rw_logdaten import plane
    _, _, Q = plane(inst, M, welt.prio, tau, 0.0, "falle")
    wenig = (M["n"][np.arange(inst.S), pi] < tau) & ~inst.welt.endzustand
    assert np.allclose(Q[wenig].max(axis=1), -100.0, atol=1e-6)


def _pruefe_hart(welt, gap_tau_1):
    v = E.hart(welt)
    assert v["qdiff"] < 1e-6
    assert v["gap_start"] == pytest.approx(gap_tau_1, abs=1e-9)
    art, text = E.verdict_gleich(v)
    if v["anders"] == 0:
        assert art == "success"
    else:
        assert v["anders"] == v["rand"] and art == "info" and "unbelegte Richtung" in text
        assert E.zahl(v["gap_start"], 3) in text
        assert ("der gap bleibt" in text) == bool(abs(v["gap_start"] - v["gap_hart"]) <= 2e-9)


def _pruefe_naeherung(welt, merkmale):
    voll = E.naeherung(welt, merkmale, C.K_MAX)
    ks = {1, 2, 20, C.K_MAX}
    if voll["divergiert"]:
        ks |= {max(1, voll["k_div"] - 1), voll["k_div"], min(C.K_MAX, voll["k_div"] + 1)}
    for k in sorted(ks):
        r = E.naeherung(welt, merkmale, k)
        art, text = E.verdict_divergenz(r, merkmale)
        if r["divergiert"] and r["k_div"] <= k:
            assert art == "error" and f"bei k = {r['k_div']}" in text and r["maxq"][-1] > 1e6
        elif r["divergiert"]:
            assert art == "warning" and f"Bei k = {k} noch nicht, aber ab k = {r['k_div']}" in text
        else:
            assert art == "info" and max(r["maxq"]) <= 1e6 and E.tausend(max(r["maxq"])) in text
            assert re.search(rf"bei k = {k} ist die Überschätzung {re.escape(E.mit_vorzeichen(r['ueb']))} und der gap {re.escape(E.zahl(r['gap']))}", text)


@pytest.mark.slow
@pytest.mark.parametrize("p", list(C.P_WERTE))
@pytest.mark.parametrize("art", list(C.ARTEN))
@pytest.mark.parametrize("seed", [908, 905])
def test_urteile_passen_zu_den_zahlen(seed, art, p):
    for n in C.NS:
        welt = E.live_welt(seed, p, art, n, 3001)
        for bel in C.BEL_NAMEN:
            for q0 in C.Q0_WERTE:
                _pruefe_ueberschaetzung(E.verlauf(welt, bel, q0))
        gap_bq0 = E.gap_batch_q0(welt)
        gaps = {}
        for tau in C.TAUS:
            gaps[tau], pi = E.gap_tau(welt, tau)
            _pruefe_tau(welt, tau, gaps[tau], gap_bq0, pi)
        _pruefe_hart(welt, gaps[1])
        for merkmale in C.MERKMALE:
            _pruefe_naeherung(welt, merkmale)
