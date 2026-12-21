"""Eigenschaften, die aus der Rechnung folgen und hier an Stichproben geprüft werden."""

import numpy as np
import pytest

import adl_naeherung as N_
import rw_logdaten as L

FAELLE = [(100, "experte", 2000), (105, "zufall", 500), (112, "schlecht", 5000), (120, "mix", 1000)]


def _daten(lab, art, n, p=0.1):
    inst = L.Inst(8, lab, p)
    M = L.zaehlmodell(inst, L.daten(inst, art, n, 7 * lab + 1))
    return inst, M, L.prioritaet(inst, 7 * lab + 1)


@pytest.mark.parametrize("lab,art,n", FAELLE)
def test_q_ist_monoton_im_startwert(lab, art, n):
    inst, M, prio = _daten(lab, art, n)
    for k in (1, 5, 20, 100):
        q = [L.fitted_q(inst, M, q0=q0, snaps={k})["snaps"][k][~inst.welt.endzustand] for q0 in (-100.0, 0.0, 10.0)]
        assert (q[0] <= q[1] + 1e-9).all() and (q[1] <= q[2] + 1e-9).all()


@pytest.mark.parametrize("lab,art,n", FAELLE)
@pytest.mark.parametrize("q0", [10.0, 0.0, -100.0])
def test_abstand_zum_fixpunkt_schrumpft_um_gamma(lab, art, n, q0):
    inst, M, prio = _daten(lab, art, n)
    _, Qf = L.fixpunkt(inst, M, prio, q0)
    snaps = L.fitted_q(inst, M, q0=q0, snaps=set(range(1, 101)))["snaps"]
    frei = ~inst.welt.endzustand
    abstand = [np.abs(snaps[k][frei] - Qf[frei]).max() for k in range(1, 101)]
    for a, b in zip(abstand, abstand[1:]):
        assert b <= inst.gamma * a + 1e-9


@pytest.mark.parametrize("lab", [100, 109, 121, 140])
def test_untere_schranke_ohne_rutschen_ueberschaetzt_nicht(lab):
    for art, n in (("zufall", 1000), ("experte", 5000)):
        inst, M, prio = _daten(lab, art, n, p=0.0)
        _, Q = L.fixpunkt(inst, M, prio, -100.0)
        assert L.ueberschaetzung(inst, Q, prio) == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize("lab,art,n", FAELLE)
def test_ein_merkmal_je_paar_ohne_strafe_ist_batch_q_mit_startwert_null(lab, art, n):
    inst, M, prio = _daten(lab, art, n)
    Phi = np.eye(inst.S * 4)
    r = N_.lineare_fqi(inst, M, Phi, 1e-12, 30, snaps={1, 7, 30})
    ref = L.fitted_q(inst, M, q0=0.0, snaps={1, 7, 30})["snaps"]
    frei = ~inst.welt.endzustand
    for k in (1, 7, 30):
        np.testing.assert_allclose(r["snaps"][k][frei], ref[k][frei], atol=1e-6)


def test_merkmale_haben_die_angegebene_groesse():
    inst = L.Inst(8, 908, 0.1)
    assert N_.merkmale(inst, "pos").shape == (4 * inst.S, 24)
    assert N_.merkmale(inst, "onehot+pos").shape == (4 * inst.S, 4 * inst.S + 12)
    with pytest.raises(ValueError):
        N_.merkmale(inst, "gibt es nicht")


def test_divergenz_bricht_ab_und_nennt_den_schritt(welt_908):
    inst, M = welt_908.inst["A"], welt_908.M["A"]
    r = N_.lineare_fqi(inst, M, N_.merkmale(inst, "pos"), 1e-3, 300)
    assert r["divergiert"] and len(r["maxq"]) == r["k_div"] and r["maxq"][-1] > 1e6 and all(v <= 1e6 for v in r["maxq"][:-1])
