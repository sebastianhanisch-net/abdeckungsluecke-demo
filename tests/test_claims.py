"""Die Zahlen der README und die Aussagen der App, abgeleitet aus adl_tabelle.json."""

from pathlib import Path

import pytest

import adl_constants as C
import adl_evaluation as E
import adl_texte as T
import rw_logdaten as L

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
PS = ("0", "0.1", "0.2")


def _werte(tabelle, p, bel, q0):
    t = tabelle["p"][p]["ueb"]
    return dict(zip(t["k"], t["werte"][bel][q0]["mittel"])), t["werte"][bel][q0]


def _steht(*texte):
    for t in texte:
        assert t in README, t


def _vz(x, stellen=2):
    return E.mit_vorzeichen(x, stellen)


def test_ueberschaetzung_mit_schrittkosten(tabelle):
    k_tief = T.tiefster_stand(tabelle, 0.1, "A", -100.0)[0]
    _steht(f"| Startwert | k = 1 | k = 10 | k = {k_tief} | k = 20 | k = 50 | am Fixpunkt |")
    for q0 in ("10", "0", "-100"):
        m, d = _werte(tabelle, "0.1", "A", q0)
        se = d["se"][-1]
        fein = tabelle["p"]["0.1"]["fein"]["mittel"]["A"][q0]
        zeile = f"| {_vz(m[1])} | {_vz(m[10])} | {_vz(fein[k_tief - 1])} | {_vz(m[20])} | {_vz(m[50])} | **{_vz(m['konv'])} ± {E.zahl(se)}** |"
        _steht(zeile)
        assert max(abs(v - m["konv"]) for v in fein[49:]) < 0.5            # „ab k = 50“ gilt für jedes k, nicht nur für die Stützpunkte


def test_tal_und_einzelne_saetze(tabelle):
    """Der tiefste Stand wird über jedes k gesucht, nicht nur über die Stützpunkte der Tabelle."""
    m, d = _werte(tabelle, "0.1", "A", "-100")
    ks, mittel = T.mittel_kurve(tabelle, 0.1, "A", -100.0)
    je_k = dict(zip(ks, mittel))
    k_tief, tief = T.tiefster_stand(tabelle, 0.1, "A", -100.0)
    assert tief == min(mittel) and 10 < k_tief < 20 and tief < 2 * je_k[10]
    _steht(f"Beim Startwert −100 fällt das Mittel erst ({_vz(je_k[10])} bei k = 10, tiefster Stand {_vz(tief)} bei k = {k_tief}) und steigt dann "
           f"({_vz(je_k[20])} bei k = 20) auf {_vz(m['konv'])}")
    for p in PS:
        tal = T.tiefster_stand(tabelle, float(p), "A", -100.0)
        _steht(f"{_vz(tal[1])} (*p* = {T.p_text(float(p))})")
        assert tal[0] == 13                                                    # „jeweils bei k = 13“
    z = tabelle["p"]["0.1"]["fein"]["zaehl"]
    assert z["k10_am_rand"] == z["datensaetze"] == 1680
    _steht(f"die daraus gelesene Politik ist da erst in {E.tausend(z['k10_ueber_rand'])} von 1 680 Sätzen besser als −100")
    q = {z_["k"]: z_ for z_ in tabelle["p"]["0.1"]["ueb"]["qstart_A_pessimist"]}
    _steht(f"im Mittel {_vz(q[10]['wert_pi'])}")
    assert q[10]["wert_pi"] > q[1]["wert_pi"]
    wachsen = [_werte(tabelle, "0.1", "A", q0)[1]["wachstum"]["ds_20_50"] for q0 in ("10", "0", "-100")]
    assert wachsen == [0, 374, 1409]
    _steht("0 Sätze (Startwert +10), 374 (0), 1 409 (−100) von 1 680")


def test_tal_ursache_start_bleibt_bis_k_13_beim_rand():
    """Start und Ziel liegen 14 Schritte auseinander: bis k = 13 kann die Zielbelohnung den Start nicht erreichen, ab k = 14 kann sie es (Stichprobe: 3 Labyrinthe, alle Datenarten)."""
    hoeher = 0
    for p in (0.0, 0.1, 0.2):
        for lab in C.MESS[:3]:
            inst = L.Inst(C.ZEILEN, lab, p)
            seed = C.seed_mess(lab)
            for art in C.ARTEN:
                M = L.zaehlmodell(inst, L.kuerze(L.daten(inst, art, max(C.NS), seed), max(C.NS)))
                snaps = L.fitted_q(inst, M, q0=-100.0, snaps={13, 14, 40})["snaps"]
                assert L.startwert(inst, snaps[13]) == pytest.approx(-100.0, abs=1e-6)
                hoeher += L.startwert(inst, snaps[14]) > -100.0 + 1e-6
    assert hoeher > 0
    _steht("Start und Ziel liegen mindestens 14 Schritte auseinander", "Bis k = 13 steht der höchste Q-Wert am Start deshalb noch bei −100")


def test_kernaussage(tabelle):
    """„Nach genügend Iterationen entscheidet der Startwert“; unterwegs weit darunter (Pessimist) oder darüber (Optimist)."""
    app = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
    assert "Nach genügend Iterationen entscheidet der Startwert, wie groß die Überschätzung ist" in app
    _steht("### Nach genügend Iterationen entscheidet der Startwert, wie groß die Überschätzung ist")
    je = {q0: T.mittel_kurve(tabelle, 0.1, "A", q0)[1] for q0 in C.Q0_WERTE}
    assert je[10.0][-1] > je[0.0][-1] + 10 > je[-100.0][-1] + 20 and je[-100.0][-1] > 1.0     # Startwert trennt; Rest beim Pessimisten
    assert min(je[-100.0]) < je[-100.0][-1] - 50 and max(je[10.0]) > je[10.0][-1] + 20        # unterwegs weit darunter bzw. darüber


@pytest.mark.parametrize("art, nah", [("zufall", True), ("experte", False)])
def test_startwert_zaehlt_nur_bei_luecken(art, nah):
    """Die Voraussetzung der Kernaussage: bei 50 000 Zufallsübergängen liegen die drei Startwerte im Mittel nah beieinander, beim Experten weit auseinander."""
    mittel = {q0: 0.0 for q0 in C.Q0_WERTE}
    for lab in C.MESS:
        inst = L.Inst(C.ZEILEN, lab, 0.1)
        seed = C.seed_mess(lab)
        prio = L.prioritaet(inst, seed)
        M = L.zaehlmodell(inst, L.kuerze(L.daten(inst, art, max(C.NS), seed), 50000))
        for q0 in C.Q0_WERTE:
            mittel[q0] += L.ueberschaetzung(inst, L.fixpunkt(inst, M, prio, q0)[1], prio) / len(C.MESS)
    spanne = max(mittel.values()) - min(mittel.values())
    assert spanne < 5 if nah else spanne > 50, mittel
    _steht("bei Zufallsfahrten mit 50 000 Übergängen liegen die drei Mittel nah beieinander, beim Experten mit 20 % Zufall und derselben Menge weit auseinander")


def test_ohne_schrittkosten(tabelle):
    m10, _ = _werte(tabelle, "0.1", "B", "10")
    m0, d0 = _werte(tabelle, "0.1", "B", "0")
    m, _ = _werte(tabelle, "0.1", "B", "-100")
    lang = tabelle["p"]["0.1"]["fein"]["lang"]
    _steht(f"am Fixpunkt {_vz(m10['konv'])} (Startwert +10), **{_vz(m0['konv'])} ± {E.zahl(d0['se'][-1])}**", f"und {_vz(m['konv'])} (Startwert −100)",
           f"{_vz(m[1])} (k = 1), {_vz(m[20])} (k = 20), {_vz(m[300])} (k = 300), {_vz(m['konv'])} am Fixpunkt", f"erst ab k = {lang['ab_k']}")
    assert abs(m[300] - m["konv"]) > 0.05 and lang["ende"] == pytest.approx(m["konv"], abs=1e-3)


def test_zwei_quellen(tabelle):
    assert _werte(tabelle, "0", "A", "-100")[1]["max_abs_konv"] < 1e-8
    _steht(f"in allen 1 680 Sätzen; mit +10 und 0 sind es {_vz(_werte(tabelle, '0', 'A', '10')[0]['konv'])} und {_vz(_werte(tabelle, '0', 'A', '0')[0]['konv'])}")
    m, d = _werte(tabelle, "0.1", "A", "-100")
    _steht(f"**{_vz(m['konv'])} ± {E.zahl(d['se'][-1])}** ({E.tausend(d['ueber'])} Sätze über +0,01, in allen {d['ueber_lab']} Labyrinthen; Median {_vz(d['median_konv'])}; "
           f"größter Wert {_vz(d['max_konv'])})")
    assert d["ueber_lab"] == 60
    k = tabelle["p"]["0.1"]["kontrolle"]["alle_drei"]
    _steht(f"{k['gierig']['datensaetze']} Sätze, in denen keine der drei Größen")
    for name in ("gierig", "fest", "zweit"):
        _steht(f"**{_vz(k[name]['mittel'])} ± {E.zahl(k[name]['se'])}**")
    assert k["gierig"]["mittel"] > 0 > k["fest"]["mittel"] > k["zweit"]["mittel"]
    k0 = tabelle["p"]["0"]["kontrolle"]["alle_drei"]
    assert all(abs(k0[n]["mittel"]) < 1e-6 for n in ("gierig", "fest", "zweit"))


def test_harter_ausschluss(tabelle):
    h = {p: tabelle["p"][p]["ueb"]["hart"] for p in PS}
    for x in h.values():
        assert x["qdiff_max"] < 1e-8 and x["verschieden_nach_rand"] == x["gap_verschieden"] and x["a_gleich_b"] == 1680
    _steht(f"in {h['0.1']['gap_verschieden']} von 1 680 Sätzen (*p* = 0,1; {h['0.1']['labyrinthe_verschieden']} Labyrinthe), in {h['0']['gap_verschieden']} "
           f"(*p* = 0) und {h['0.2']['gap_verschieden']} (*p* = 0,2)")
    z = tabelle["p"]["0.1"]["fein"]["zaehl"]
    assert z["saetze_mit_leeren"] > 0
    _steht(f"Zellen ganz ohne Beleg gibt es bei *p* = 0,1 in {E.tausend(z['saetze_mit_leeren'])} von 1 680 Sätzen")


def test_festes_und_abgestimmtes_tau(tabelle):
    """Die Vergleichsbasis steht dabei: was das feste τ = 1 schon allein schafft."""
    t = tabelle["p"]["0.1"]["tau"]
    fest, stern, gegen_fest = t["vergleich"]["fest1_bq0"], t["vergleich"]["bq0"], t["vergleich"]["tau1"]
    for x in (fest, stern, gegen_fest):
        assert sum(x) == 28
    assert fest[2] == stern[2] == gegen_fest[2] == 0
    _steht(f"Schon das **feste τ = 1** ist gegenüber dem Startwert 0 in **{fest[0]} von 28** Fällen besser",
           f"in {stern[0]} besser als der Startwert 0, gegenüber τ = 1 nur in {gegen_fest[0]}, in keinem schlechter",
           f"nur in {t['eindeutig']} von 28 Fällen ist es von jedem anderen klar getrennt")
    for p in ("0", "0.2"):
        v = tabelle["p"][p]["tau"]["vergleich"]
        _steht(f"{v['fest1_bq0'][0]} / {v['bq0'][0]} / {v['tau1'][0]} (*p* = {T.p_text(float(p))})")


def test_naeherung(tabelle):
    lin = {p: tabelle["p"][p]["lin"] for p in PS}
    for p in PS:
        assert lin[p]["onehot+pos|0.001"]["divergiert"] == lin[p]["onehot+pos|1e-09"]["divergiert"]
    zelle = lambda p, m: lin[p][f"{m}|0.001"]                                    # noqa: E731
    anteil = lambda p: f"{E.tausend(zelle(p, 'pos')['divergiert'])} ({round(100 * zelle(p, 'pos')['anteil'])} %)"   # noqa: E731
    _steht(f"| Position + Zelle | {zelle('0', 'onehot+pos')['divergiert']} von 1 680 | **{zelle('0.1', 'onehot+pos')['divergiert']} von 1 680** | "
           f"{zelle('0.2', 'onehot+pos')['divergiert']} von 1 680 |", f"| {anteil('0')} | **{anteil('0.1')}** | {anteil('0.2')} |")
    pos = zelle("0.1", "pos")
    bis = pos["bis_k"]
    _steht(f"{round(100 * bis[19])} % bis k = 20, {round(100 * bis[49])} % bei k = 50, {round(100 * bis[99])} % bei k = 100, {round(100 * bis[199])} % bei k = 200, "
           f"{round(100 * bis[299])} % bei k = 300", f"Anteil von im Mittel {E.zahl(pos['anteil_lab_mittel'])} ± {E.zahl(pos['anteil_lab_se'])} der 28 Sätze betroffen (Spanne 0 bis {E.zahl(pos['lab_max'])})")
    hot, rest = zelle("0.1", "onehot+pos")["rest"], pos["rest"]
    _steht(f"{_vz(hot['ueb_mittel_lab'])} ± {E.zahl(hot['ueb_se_lab'])} Überschätzung (Median {_vz(hot['ueb_median'])}, gap {E.zahl(hot['gap_mittel'], 3)})",
           f"({E.tausend(rest['datensaetze'])} nicht davongelaufene Sätze) im Median {_vz(rest['ueb_median'])} Überschätzung und gap {E.zahl(rest['gap_mittel'], 3)}",
           f"liegen {rest['nahe_schranke']} Sätze bei k = 300")


def test_messreihe_gleiche_saetze_je_p(tabelle):
    for p in PS:
        assert tabelle["p"][p]["ueb"]["hart"]["datensaetze"] == 1680


@pytest.mark.parametrize("p", [0.0, 0.1, 0.2])
@pytest.mark.parametrize("bel", ["A", "B"])
@pytest.mark.parametrize("q0", list(C.Q0_WERTE))
def test_hinweis_unter_der_kurve_stimmt_mit_der_tabelle(tabelle, p, bel, q0):
    text = T.hinweis_mittel(tabelle, p, bel, q0)
    ks, mittel = T.mittel_kurve(tabelle, p, bel, q0)
    ab = T.ab_wann(ks, mittel, T.TOLERANZ[bel])
    if ab is not None:
        assert f"ab k = {ab} " in text
        assert all(abs(m - mittel[-1]) <= T.TOLERANZ[bel] for k, m in zip(ks[:-1], mittel[:-1]) if k >= ab)
    else:
        lang = tabelle["p"][T.pk(p)]["fein"]["lang"]
        assert (bel == "B" and q0 == -100.0 and f"ab k = {lang['ab_k']} " in text) or "noch nicht erreicht" in text
    # fällt die Kurve unterwegs deutlich unter Anfang und Grenzwert, steht der tiefste Stand dabei
    spiel = T.TOLERANZ[bel]
    tief = min(mittel[:-1])
    if tief < mittel[0] - spiel and tief < mittel[-1] - spiel:
        assert f"Unterwegs fällt das Mittel bis {E.zahl(tief)} (bei k = {ks[mittel.index(tief)]})" in text
    else:
        assert "Unterwegs" not in text


def test_satz_rutschen(tabelle):
    w = T.rutschen_werte(tabelle)
    assert abs(w[0]) < 1e-8 and w[1] > 1.0 and w[2] > 1.0
    assert "Mit Rutschen bleibt ein Rest" in T.satz_rutschen(tabelle)


@pytest.mark.parametrize("p", [0.0, 0.1, 0.2])
def test_saetze_zur_beschraenkung_und_naeherung(tabelle, p):
    assert "1 680 Datensätzen" in T.satz_hart(tabelle, p)
    lin = tabelle["p"][T.pk(p)]["lin"]
    assert E.tausend(lin["pos|0.001"]["divergiert"]) in T.satz_anteil(tabelle, p)
    assert "gap" in T.satz_tau_mittel(tabelle, p, "experte", 20000, 1)


def test_keine_planungsbegriffe_in_den_texten():
    wurzel = Path(__file__).resolve().parent.parent
    dateien = [p for p in wurzel.rglob("*") if p.suffix in (".py", ".md", ".json", ".yml", ".txt") and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts]
    verboten = ("erweiterung-" + "planung", "PLAN" + "-0", "BAU" + "-B", "Vor" + "messung", "messung" + "_plan")
    for d in dateien:
        if d.name.startswith("rw_"):
            continue
        text = d.read_text(encoding="utf-8")
        for wort in verboten:
            assert wort not in text, (d.name, wort)
        assert "C:" + "\\Users" not in text and "C:" + "/Users" not in text, d.name
