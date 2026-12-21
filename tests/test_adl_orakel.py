"""Gegenrechnungen auf einem anderen Weg: das Ersatz-MDP (Fujimoto, Meger, Precup 2019, Satz 1) aus den Rohdaten von Hand gebaut und mit eigener Wertiteration gelöst,
Q* im wahren Modell, harter Ausschluss, die Umrechnung zwischen den beiden Belohnungen und die Mini-Instanz."""

import itertools

import numpy as np
import pytest

import adl_evaluation as E
import adl_hand as H
import adl_messung as Me
import rw_logdaten as L
import rw_loeser
from rw_welt import baue_welt


def ersatz_mdp_loesen(inst, D, q0, tol=1e-12):
    """S + 1 Zustände; nie gefahrene Paare gehen in den zusätzlichen Endzustand mit Belohnung q0. Häufigkeiten von Hand gezählt."""
    S = inst.S
    n = np.zeros((S, 4))
    P = np.zeros((S + 1, 4, S + 1))
    R = np.zeros((S + 1, 4))
    s, a, r, s2 = (x.tolist() for x in L.flach(D))
    for si, ai, ri, s2i in zip(s, a, r, s2):
        n[si, ai] += 1
        P[si, ai, s2i] += 1
        R[si, ai] += ri
    for si in range(S):
        for ai in range(4):
            if n[si, ai]:
                P[si, ai] /= n[si, ai]
                R[si, ai] /= n[si, ai]
            else:
                P[si, ai, S] = 1.0
                R[si, ai] = q0
    ende = np.append(inst.welt.endzustand, True)
    V = np.zeros(S + 1)
    for _ in range(20000):
        Q = R + inst.gamma * np.einsum("sat,t->sa", P, V)
        neu = Q.max(axis=1)
        neu[ende] = 0.0
        if np.abs(neu - V).max() < tol:
            break
        V = neu
    Q = R + inst.gamma * np.einsum("sat,t->sa", P, neu)
    return Q[:S]


@pytest.mark.parametrize("lab,art,n", [(100, "experte", 2000), (101, "zufall", 1000), (102, "schlecht", 5000), (103, "mix", 500)])
@pytest.mark.parametrize("q0", [10.0, 0.0, -100.0])
def test_batch_q_gleich_ersatz_mdp_aus_den_rohdaten(lab, art, n, q0):
    inst = L.Inst(8, lab, 0.1)
    D = L.daten(inst, art, n, 7 * lab + 1)
    M = L.zaehlmodell(inst, D)
    prio = L.prioritaet(inst, 7 * lab + 1)
    Q_hand = ersatz_mdp_loesen(inst, D, q0)
    nicht_ende = ~inst.welt.endzustand
    _, Q_fix = L.fixpunkt(inst, M, prio, q0)
    Q_it = L.fitted_q(inst, M, q0=q0, tol=1e-13)["Q"]
    np.testing.assert_allclose(Q_fix[nicht_ende], Q_hand[nicht_ende], atol=1e-7)
    np.testing.assert_allclose(Q_it[nicht_ende], Q_hand[nicht_ende], atol=1e-7)


def test_batch_q_im_wahren_modell_ergibt_q_stern():
    inst = L.Inst(8, 108, 0.2)
    w = inst.welt
    M = dict(n=np.ones((inst.S, 4)), P=w.P.copy(), R=inst.bel.erwartet(w).copy())
    ende = w.endzustand
    M["P"][ende] = 0.0
    M["R"][ende] = 0.0
    Q = L.fitted_q(inst, M, q0=0.0, tol=1e-13)["Q"]
    loesung = rw_loeser.politik_iteration(w, inst.bel)
    np.testing.assert_allclose(Q.max(axis=1)[~ende], loesung.V[~ende], atol=1e-7)


@pytest.mark.parametrize("lab", [100, 104, 111])
@pytest.mark.parametrize("art,n", [("zufall", 500), ("schlecht", 2000), ("experte", 10000)])
def test_harter_ausschluss_gegen_startwert_minus_100(lab, art, n):
    """Q-Werte der belegten Paare gleich; Politik gleich außer in Zuständen mit Gleichstand am Rand (diese werden ausgelassen und gezählt)."""
    inst = L.Inst(8, lab, 0.1)
    M = L.zaehlmodell(inst, L.daten(inst, art, n, 7 * lab + 1))
    prio = L.prioritaet(inst, 7 * lab + 1)
    v = Me.harter_vergleich(inst, M, prio)
    assert v["qdiff"] < 1e-8
    _, Q = L.fixpunkt(inst, M, prio, -100.0)
    am_rand = (np.abs(Q.max(axis=1) + 100.0) < 1e-6) & (M["n"][np.arange(inst.S), v["pi_start"]] < 1)
    anders = (v["pi_start"] != v["pi_hart"]) & ~inst.welt.endzustand
    assert not (anders & ~am_rand).any()
    assert v["anders"] == int(anders.sum()) == v["rand"]


@pytest.mark.parametrize("lab", [100, 107, 130])
def test_belohnung_a_mit_minus_100_gleich_b_mit_0(lab):
    a = L.Inst(8, lab, 0.1)
    b = a.mit_belohnung(L.BELOHNUNG_B)
    D = L.daten(a, "mix", 2000, 7 * lab + 1)
    Ma, Mb = L.zaehlmodell(a, D), L.zaehlmodell(b, L.daten_belohnung_b(D))
    prio = L.prioritaet(a, 7 * lab + 1)
    pia, Qa = L.fixpunkt(a, Ma, prio, -100.0)
    pib, Qb = L.fixpunkt(b, Mb, prio, 0.0)
    nicht_ende = ~a.welt.endzustand
    np.testing.assert_allclose(Qa[nicht_ende] + 100.0, 10.9 * Qb[nicht_ende], atol=1e-6)
    assert a.gap(pia) == pytest.approx(b.gap(pib), abs=1e-9)


@pytest.mark.parametrize("breite,va,vb", [(2, 9.0, 10.0), (3, 7.91, 9.9)])
def test_umrechnung_der_belohnungen_von_hand(breite, va, vb):
    """Gang mit 1 oder 2 Schritten bis zum Ziel: V_A + 100 = 10,9 · V_B."""
    welt = baue_welt(np.zeros((1, breite), dtype=bool), p=0.0)
    a = L.Inst(welt=welt)
    b = a.mit_belohnung(L.BELOHNUNG_B)
    assert a.vstar == pytest.approx(va, abs=1e-9)
    assert b.vstar == pytest.approx(vb, abs=1e-9)
    assert a.vstar + 100.0 == pytest.approx(10.9 * b.vstar, abs=1e-9)


def _zufallswert_gang():
    """Wert der Zufallspolitik im Gang 1 x 4 (γ = 0,9) aus dem 3 x 3 Gleichungssystem: je Zelle 1/4 Westen, 1/4 Osten, 1/2 bleibt (Wand)."""
    g = 0.9
    A = np.array([[1 - g * 0.75, -g * 0.25, 0.0], [-g * 0.25, 1 - g * 0.5, -g * 0.25], [0.0, -g * 0.25, 1 - g * 0.5]])
    b = np.array([-1.0, -1.0, -1.0 + 0.25 * 2.0])
    return np.linalg.solve(A, b)[0]


def test_mini_instanz_von_hand():
    erwartet = {2.0: (2.0, -10.0, 12.0), 0.0: (0.0, -10.0, 10.0), -10.0: (-109 / 100, -109 / 100, 0.0)}
    for zeile in H.tabelle():
        schaetzung, wert, ueb = erwartet[zeile["q0"]]
        assert zeile["schaetzung"] == pytest.approx(schaetzung, abs=1e-9)
        assert zeile["wert"] == pytest.approx(wert, abs=1e-9)
        assert zeile["ueberschaetzung"] == pytest.approx(ueb, abs=1e-9)
    vstar, vz = -109 / 100, _zufallswert_gang()
    gaps = {z["q0"]: z["gap"] for z in H.tabelle()}
    assert gaps[2.0] == pytest.approx((vstar + 10.0) / (vstar - vz), abs=1e-9) == pytest.approx(3457 / 2457, abs=1e-9)
    assert gaps[0.0] == pytest.approx(gaps[2.0], abs=1e-12)
    assert gaps[-10.0] == pytest.approx(0.0, abs=1e-9)
    assert [z["richtungen"] for z in H.tabelle()][2] == "→→→"


def test_beschraenkung_in_der_mini_instanz_ist_derselbe_weg_wie_die_untere_schranke():
    inst = H.instanz()
    M = L.zaehlmodell(inst, L.daten_aus_liste([tuple(u) for u in H.UEBERGAENGE]))
    prio = L.prioritaet(inst, 424242)
    pi = L.plane(inst, M, prio, 1, 0.0, "falle")[0]
    assert inst.gap(pi) == pytest.approx(0.0, abs=1e-9)


def test_maximum_verrauschter_schaetzungen_zwei_muenzen():
    """Zwei Richtungen mit wahrem Wert 1/2, je ein Beleg 0 oder 1: das Maximum ist im Mittel 3/4."""
    inst = H.instanz()
    start = inst.welt.start
    maxima = []
    for r_nord, r_ost in itertools.product((0.0, 1.0), repeat=2):
        D = L.daten_aus_liste([(start, 0, r_nord, inst.welt.ziel), (start, 1, r_ost, inst.welt.ziel)])
        _, Q = L.fixpunkt(inst, L.zaehlmodell(inst, D), L.prioritaet(inst, 1), -10.0)
        maxima.append(Q[start].max())
    assert np.mean(maxima) == pytest.approx(0.75, abs=1e-12)


def test_ueberschaetzung_mit_einem_einzigen_uebergang():
    inst = L.Inst(8, 908, 0.1)
    start = inst.welt.start
    D = L.daten_aus_liste([(start, 0, -1.0, int(inst.welt.bewegung[start, 0]))])
    M = L.zaehlmodell(inst, D)
    prio = L.prioritaet(inst, 5)
    pi, Q = L.fixpunkt(inst, M, prio, 10.0)
    assert L.ueberschaetzung(inst, Q, prio) == pytest.approx(10.0 - inst.wert(pi), abs=1e-9)


def test_lauf_der_app_gegen_zweite_rechnung(welt_908):
    """Überschätzung nach k Iterationen und am Fixpunkt aus eigener Schleife (ohne die Kern-Iteration)."""
    inst, M, prio = welt_908.inst["A"], welt_908.M["A"], welt_908.prio
    lauf = E.verlauf(welt_908, "A", 0.0, k_max=20)
    Q = np.zeros((inst.S, 4))
    ende = inst.welt.endzustand
    for k in range(1, 21):
        V = Q.max(axis=1)
        V[ende] = 0.0
        Q = np.where(M["n"] > 0, M["R"] + inst.gamma * np.einsum("sat,t->sa", M["P"], V), 0.0)
        pi = L.politik_aus_q(Q, prio)
        assert lauf["ueb"][k - 1] == pytest.approx(Q[inst.welt.start].max() - inst.wert(pi), abs=1e-9)
