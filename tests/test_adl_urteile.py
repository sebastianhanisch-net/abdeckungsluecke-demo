"""Urteilsfunktionen: jeder Zweig, mit den Zahlen, aus denen er entsteht."""

import numpy as np

import adl_evaluation as E


def test_ueberschaetzung_drei_arten():
    assert E.verdict_ueberschaetzung(46.4)[0] == "warning"
    assert "+46,40" in E.verdict_ueberschaetzung(46.4)[1]
    assert E.verdict_ueberschaetzung(-8.1)[0] == "info"
    assert "weniger Ertrag" in E.verdict_ueberschaetzung(-8.1)[1]
    assert E.verdict_ueberschaetzung(0.05)[0] == "success"
    assert E.verdict_ueberschaetzung(1.0)[0] == "success" and E.verdict_ueberschaetzung(1.0001)[0] == "warning"


def test_saettigung():
    fest = np.full(300, 46.4)
    assert E.verdict_saettigung(fest, 46.4)[0] == "success"
    steigend = np.linspace(-99.0, -0.09, 300)
    art, text = E.verdict_saettigung(steigend, 0.29)
    assert art == "info" and "fehlen noch 0,38" in text
    spaet = np.concatenate([np.full(100, 9.0), np.full(200, 3.0)])
    art, text = E.verdict_saettigung(spaet, 3.0)
    assert art == "info" and "ist er erreicht" in text and "6,00" in text


def test_tau():
    assert E.verdict_tau(1, 0.0, 1.05)[0] == "success"
    assert E.verdict_tau(3, 0.4, 1.0) == ("info", "τ = 3 hilft, löst die Welt aber nicht (gap 0,40 mit τ = 3, 1,00 mit Startwert 0 und ohne Beschränkung).")
    assert "schadet" in E.verdict_tau(50, 1.2, 0.4)[1]
    assert "hilft τ = 1 nicht" in E.verdict_tau(1, 1.05, 1.05)[1]


def _v(anders, rand, a=0.1, b=0.1):
    return dict(qdiff=1e-11, anders=anders, rand=rand, gap_start=a, gap_hart=b)


def test_gleich():
    assert E.verdict_gleich(_v(0, 0))[0] == "success"
    assert "in jedem Zustand dieselbe Richtung" in E.verdict_gleich(_v(0, 0))[1]
    art, text = E.verdict_gleich(_v(2, 2))
    assert art == "info" and "2 Zuständen" in text and "der gap bleibt" in text
    art, text = E.verdict_gleich(_v(1, 1, 0.5, 0.4))
    assert art == "info" and "1 Zustand " in text and "0,500" in text and "0,400" in text
    assert E.verdict_gleich(_v(2, 1, 0.5, 0.4))[0] == "warning"


def test_divergenz():
    r = dict(maxq=[1.0] * 101, divergiert=True, k_div=101, k=300, gap=None, ueb=None)
    assert E.verdict_divergenz(r, "pos")[0] == "error" and "bei k = 101" in E.verdict_divergenz(r, "pos")[1]
    assert E.verdict_divergenz(dict(r, k=50), "pos")[0] == "warning"
    ok = dict(maxq=[94.5] * 300, divergiert=False, k_div=None, k=300, gap=0.94, ueb=85.99)
    art, text = E.verdict_divergenz(ok, "onehot+pos")
    assert art == "info" and "+85,99" in text and "0,94" in text


def test_zahlenformat():
    assert E.zahl(-0.001) == "0,00"
    assert E.zahl(-8.1) == "−8,10"
    assert E.mit_vorzeichen(3.22) == "+3,22" and E.mit_vorzeichen(-0.0004) == "0,00"
    assert E.tausend(20000) == "20 000"
