"""Die vorgerechnete Messreihe (adl_tabelle.json): vollständig, in sich stimmig, und an einem Labyrinth neu nachgerechnet."""

import numpy as np
import pytest

import adl_constants as C
import adl_messung as Me


def test_tabelle_vollstaendig(tabelle):
    assert set(tabelle["p"]) == {"0", "0.1", "0.2"}
    for p, t in tabelle["p"].items():
        assert t["ueb"]["labyrinthe"] == list(C.MESS)
        assert t["ueb"]["k"] == list(C.SNAPS) + ["konv"]
        assert t["ueb"]["hart"]["datensaetze"] == 1680
        assert t["lin"]["pos|0.001"]["datensaetze"] == 1680
        assert len(t["tau"]["zellen"]) == 28
        assert t["fein"]["zaehl"]["datensaetze"] == 1680
        for bel in ("A", "B"):
            assert all(len(v) == C.K_MAX for v in t["fein"]["mittel"][bel].values())


def test_jedes_k_stimmt_an_den_stuetzpunkten_mit_der_tabelle(tabelle):
    """Zwei getrennte Läufe (Stützpunkte und jedes k) müssen an den gemeinsamen k dasselbe Mittel haben."""
    for t in tabelle["p"].values():
        for bel in ("A", "B"):
            for q0, d in t["ueb"]["werte"][bel].items():
                fein = t["fein"]["mittel"][bel][q0]
                np.testing.assert_allclose([fein[k - 1] for k in C.SNAPS], d["mittel"][:-1], atol=2e-4)


def test_mittel_ist_das_mittel_der_labyrinthe(tabelle):
    for t in tabelle["p"].values():
        for bel in ("A", "B"):
            for d in t["ueb"]["werte"][bel].values():
                np.testing.assert_allclose(np.mean(d["lab_mittel"], axis=0), d["mittel"], atol=1e-5)


@pytest.mark.slow
@pytest.mark.parametrize("p", [0.1, 0.0])
def test_ueberschaetzung_eines_labyrinths_neu_gerechnet(tabelle, p):
    zeilen = Me.lab_ueb(C.MESS[0], p)
    for bel in ("A", "B"):
        for q0 in C.Q0_WERTE:
            gespeichert = tabelle["p"][f"{p:g}"]["ueb"]["werte"][bel][f"{q0:g}"]["lab_mittel"][0]
            np.testing.assert_allclose(Me.lab_mittel(zeilen, bel, q0), gespeichert, atol=1e-4)


@pytest.mark.slow
def test_naeherung_eines_labyrinths_neu_gerechnet(tabelle):
    """Anteil davongelaufener Datensätze eines Labyrinths; ein Datensatz Spielraum, weil Werte knapp an der Marke liegen können."""
    zeilen = Me.lab_lin(C.MESS[0], 0.1)
    for m, lam in Me.VARIANTEN:
        anteil = np.mean([z["div"] for z in zeilen if z["merkmale"] == m and z["lam"] == lam])
        assert anteil == pytest.approx(tabelle["p"]["0.1"]["lin"][f"{m}|{lam:g}"]["anteil_lab"][0], abs=1.5 / 28)


@pytest.mark.slow
def test_beschraenkung_eines_labyrinths_neu_gerechnet(tabelle):
    zeilen = Me.lab_tau(C.MESS[0], 0.1)
    np.testing.assert_allclose([z["tau"] for z in zeilen], tabelle["p"]["0.1"]["tau"]["lab_tau_mess"][str(C.MESS[0])], atol=1e-4)


@pytest.mark.slow
def test_kontrolle_modellwert_stimmt_mit_dem_fixpunkt():
    zeilen = Me.lab_kontrolle(C.MESS[0], 0.1)
    assert max(z["pruef"] for z in zeilen) < 1e-6
    assert any(z["x0g"] and z["x0f"] and z["x0s"] for z in zeilen)


def test_ab_wann():
    import adl_texte as T
    assert T.ab_wann([1, 2, 5, "konv"], [10.0, 5.0, 4.6, 4.5], 0.5) == 2
    assert T.ab_wann([1, 2, "konv"], [10.0, 5.0, 4.0], 0.5) is None
    assert T.ab_wann([1, 2, "konv"], [4.0, 4.0, 4.0], 0.5) == 1
