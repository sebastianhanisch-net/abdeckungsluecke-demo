"""Abbildungen: feste Achsen, richtige Markierungen."""

import numpy as np

import adl_constants as C
import adl_evaluation as E
import adl_visualization as V


def _fest(fig):
    assert all(a.fixedrange for a in list(fig.select_xaxes()) + list(fig.select_yaxes()))


def test_alle_bilder_mit_festen_achsen(welt_908):
    lauf = E.verlauf(welt_908, "A", -100.0, k_max=30)
    _fest(V.build_ueberschaetzung(lauf["ueb"], lauf["konv"], -100.0, [1, 10, "konv"], [-0.4, -24.5, 3.2]))
    _fest(V.build_raster(welt_908.inst["A"], lauf["pi"], lauf["n"]))
    _fest(V.build_rutschen(C.P_WERTE, [0.0, 3.2, 2.0]))
    _fest(V.build_tau(C.TAUS, [0.0] * 7, [0.1] * 7, 1.0, 3))
    _fest(V.build_maxq([1.0, 10.0, 2e6], 300, "pos"))
    _fest(V.build_anteil({"pos": [0.0, 0.3], "onehot+pos": [0.0, 0.0]}, 0.1))


def test_raster_markiert_genau_die_unbelegten_paare(welt_908):
    inst = welt_908.inst["A"]
    n = welt_908.M["A"]["n"]
    pi = np.zeros(inst.S, dtype=int)
    fig = V.build_raster(inst, pi, n)
    dreiecke = [s for s in fig.layout.shapes if s.type == "path"]
    frei = ~inst.welt.endzustand
    assert len(dreiecke) == 4 * int(frei.sum())
    assert sum(s.fillcolor == C.FARBE_UNBELEGT for s in dreiecke) == int((n[frei] < 1).sum())
    rahmen = [s for s in fig.layout.shapes if s.type == "rect" and s.line.width == 3]
    assert len(rahmen) == int((n[np.arange(inst.S), pi][frei] < 1).sum())


def test_achse_ueberschaetzung_umfasst_alle_werte():
    fig = V.build_ueberschaetzung(np.array([-99.0, 0.3]), 0.3, -100.0, [1, "konv"], [100.0, 0.3])
    lo, hi = fig.layout.yaxis.range
    assert lo < -99.0 and hi > 100.0
