"""Die Schnellstarts halten, was ihre Hilfetexte sagen; die Auswahlregel für Welt 905 stimmt."""

import numpy as np
import pytest

import adl_constants as C
import adl_evaluation as E


def _welt(name):
    q = C.PRESETS[name]
    return E.live_welt(q["welt"], q["p"], q["art"], q["n"], q["dseed"])


def test_experte_viele_daten(welt_908):
    """Voreinstellung der App: viel Ungesehenes; Optimist und Nullwert überschätzen stark, die untere Schranke nicht; τ = 1 löst die Welt."""
    assert welt_908.abdeckung == pytest.approx(0.677, abs=0.001)
    ueb = {q0: E.verlauf(welt_908, "A", q0, k_max=50)["konv"] for q0 in C.Q0_WERTE}
    assert ueb[10.0] == pytest.approx(107.8, abs=0.1)
    assert ueb[0.0] == pytest.approx(98.0, abs=0.1)
    assert ueb[-100.0] == pytest.approx(0.05, abs=0.05)
    assert E.verlauf(welt_908, "A", 0.0, k_max=2)["gap"] == pytest.approx(1.049, abs=0.001)
    assert E.gap_tau(welt_908, 1)[0] < 0.005                                              # angezeigt als 0,00


def test_tal_bei_pessimist_in_der_voreinstellung(welt_908):
    """Der tiefste Stand der Voreinstellung liegt zwischen den Stützpunkten der Messreihe; gesucht wird über jedes k."""
    ueb = E.verlauf(welt_908, "A", -100.0, k_max=C.K_MAX)["ueb"]
    assert int(ueb.argmin()) + 1 == 13 and ueb.min() == pytest.approx(-93.73, abs=0.05)
    assert ueb[9] == pytest.approx(-8.1, abs=0.1)


def test_naeherung_in_der_voreinstellung(welt_908):
    pos = E.naeherung(welt_908, "pos", 300)
    assert pos["divergiert"] and 90 <= pos["k_div"] <= 115                                         # gemessen 101
    hot = E.naeherung(welt_908, "onehot+pos", 300)
    assert not hot["divergiert"]
    assert hot["gap"] == pytest.approx(0.942, abs=0.02) and hot["ueb"] == pytest.approx(85.99, abs=0.5)


def test_rest_trotz_pessimist():
    welt = _welt("Rest trotz Pessimist")
    assert E.verlauf(welt, "A", -100.0, k_max=2)["konv"] == pytest.approx(17.9, abs=0.1)
    assert E.gap_tau(welt, 1)[0] == pytest.approx(0.200, abs=0.002)


def test_auswahlregel_fuer_die_zweite_welt():
    """Welt 905 ist der kleinste Welt-Zufalls-Seed ab 900, bei dem 2 000 Zufallsübergänge mit Startwert −100 mindestens +10 Überschätzung ergeben."""
    werte = [E.verlauf(E.live_welt(s, 0.1, "zufall", 2000, 3001), "A", -100.0, k_max=2)["konv"] for s in range(900, 906)]
    assert all(v < 10.0 for v in werte[:5]) and werte[5] >= 10.0


def test_rest_haengt_am_protokoll_seed():
    """Mit dem nächsten Protokoll-Zufalls-Seed ist der Rest in Welt 905 verschwunden (deshalb steht das so in Hilfetext und README)."""
    assert E.verlauf(E.live_welt(905, 0.1, "zufall", 2000, 3002), "A", -100.0, k_max=2)["konv"] == pytest.approx(0.0, abs=0.005)


def test_zufallsfahrten_zu_wenig_und_genug():
    wenig, genug = _welt("Zufallsfahrten, zu wenig"), _welt("Zufallsfahrten, genug")
    assert E.gap_tau(wenig, 1)[0] > 0.9
    assert E.gap_tau(genug, 1)[0] < 0.05 and E.gap_batch_q0(genug) < 0.05
    # „mit Startwert 0 oder −100 und mit τ bis 2 ist die Welt gelöst“ – und nur damit
    start = {q0: E.verlauf(genug, "A", q0, k_max=2)["gap"] for q0 in C.Q0_WERTE}
    assert start[0.0] < 0.005 and start[-100.0] < 0.005 and start[10.0] > 0.1
    gaps = {tau: E.gap_tau(genug, tau)[0] for tau in C.TAUS}
    assert all(gaps[t] < 0.005 for t in C.TAUS if t <= 2) and all(gaps[t] > 1.0 for t in C.TAUS if t > 2)


def test_ohne_rutschen():
    assert E.verlauf(_welt("Ohne Rutschen"), "A", -100.0, k_max=2)["konv"] == pytest.approx(0.0, abs=1e-8)


def test_voreinstellungen_liegen_in_den_grenzen():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for q in C.PRESETS.values():
        assert q["p"] in C.P_WERTE and q["art"] in C.ARTEN and q["n"] in C.NS
        assert C.SEED_MIN <= q["welt"] <= C.SEED_MAX and C.SEED_MIN <= q["dseed"] <= C.SEED_MAX
    erstes = next(iter(C.PRESETS.values()))
    assert erstes == dict(welt=C.DEFAULT_WELT, p=C.DEFAULT_P, art=C.DEFAULT_ART, n=C.DEFAULT_N, dseed=C.DEFAULT_DATENSEED)
