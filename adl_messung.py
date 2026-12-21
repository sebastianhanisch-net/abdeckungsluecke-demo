"""Die Messreihe hinter adl_tabelle.json: je Labyrinth eine Rechnung, dann die Zusammenfassung über die 60 Mess-Labyrinthe.

Ein Labyrinth liefert 28 Datensätze (4 Datenarten × 7 Mengen; die kleineren Mengen sind in den größeren enthalten, die 28 Datensätze eines Labyrinths sind
also nicht unabhängig). Die unabhängige Einheit für „±“ ist das Labyrinth. Daten-Zufalls-Seed je Labyrinth: 7 · Labyrinth + 1 (Abstimmen: + 3,
unabhängige Zweitdaten: + 11). tools/adl_messen.py ruft dieselben Funktionen für alle Labyrinthe auf."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import adl_constants as C
import adl_naeherung as N_
import rw_logdaten as L

TABELLE = Path(__file__).resolve().parent / "adl_tabelle.json"
BELS = ("A", "B")
KS = tuple(C.SNAPS) + ("konv",)
TOL_GAP = 2e-9                       # ab diesem Unterschied gelten zwei gap-Werte als verschieden
VARIANTEN = (("onehot+pos", 1e-3), ("onehot+pos", 1e-9), ("pos", 1e-3))
TOL_WACHSTUM = 0.05                  # Zunahme der Überschätzung, ab der wir „wächst“ zählen
KLASSEN = ((0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 0.95), (0.95, 1.01))   # Abdeckungsklassen


def belohnungen(inst):
    """{'A': Aufgabe mit Schrittkosten, 'B': ohne Schrittkosten}; dieselbe Welt."""
    return {"A": inst, "B": inst.mit_belohnung(L.BELOHNUNG_B)}


def zaehlmodelle(inst_je_bel, D):
    return {"A": L.zaehlmodell(inst_je_bel["A"], D), "B": L.zaehlmodell(inst_je_bel["B"], L.daten_belohnung_b(D))}


def harter_vergleich(inst, M, prio):
    """Startwert −100 (= τ = 1) gegen den harten Ausschluss unbelegter Paare: Q-Werte, Politik, gap, Gleichstände am Rand."""
    _, Qf = L.fixpunkt(inst, M, prio, inst.vmin)
    Qm = L.fitted_q(inst, M, tau=1, ausschluss=True)["Q"]
    pim = L.politik_aus_q(Qm, prio)
    pib = L.politik_aus_q(Qf, prio)
    end = inst.welt.endzustand
    belegt = M["n"] >= 1
    qdiff = float(np.abs(Qm - Qf)[belegt & ~end[:, None]].max()) if (belegt & ~end[:, None]).any() else 0.0
    anders = (pim != pib) & ~end
    rand = L.rand_zustaende(inst, Qf, M["n"], pib) & anders
    return dict(qdiff=qdiff, anders=int(anders.sum()), rand=int(rand.sum()), gap_start=float(inst.gap(pib)), gap_hart=float(inst.gap(pim)),
                pi_start=pib, pi_hart=pim)


# ---------------------------------------------------------------- Überschätzung über k
def lab_ueb(lab, p):
    """Liste von 28 Datensätzen eines Labyrinths: Überschätzung je (Belohnung, Startwert, k), dazu max Q am Start, gap (konvergiert), Vergleich mit dem harten Ausschluss."""
    inst = L.Inst(C.ZEILEN, lab, p)
    I = belohnungen(inst)
    seed = C.seed_mess(lab)
    prio = L.prioritaet(inst, seed)
    zeilen = []
    for art in C.ARTEN:
        Dmax = L.daten(inst, art, max(C.NS), seed)
        for n_ueb in C.NS:
            D = L.kuerze(Dmax, n_ueb)
            M = zaehlmodelle(I, D)
            z = dict(art=art, N=n_ueb, abd=L.abdeckung(inst, M["A"]["n"]), ueb={}, qstart={}, gap={})
            for bel in BELS:
                for q0 in C.Q0_WERTE:
                    snaps = L.fitted_q(I[bel], M[bel], q0=q0, snaps=set(C.SNAPS))["snaps"]
                    _, Qk = L.fixpunkt(I[bel], M[bel], prio, q0)
                    Qs = [snaps[k] for k in C.SNAPS] + [Qk]
                    z["ueb"][bel, q0] = [L.ueberschaetzung(I[bel], Q, prio) for Q in Qs]
                    z["qstart"][bel, q0] = [L.startwert(I[bel], Q) for Q in Qs]
                    z["gap"][bel, q0] = float(I[bel].gap(L.politik_aus_q(Qk, prio)))
            v = harter_vergleich(inst, M["A"], prio)
            z["hart"] = {k: v[k] for k in ("qdiff", "anders", "rand", "gap_start", "gap_hart")}
            zeilen.append(z)
    return zeilen


def lab_mittel(zeilen, bel, q0):
    """Mittel über die 28 Datensätze eines Labyrinths, je k."""
    return np.array([z["ueb"][bel, q0] for z in zeilen]).mean(axis=0)


def _se(x):
    x = np.asarray(x, dtype=float)
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def _r(x, stellen=6):
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_r(y, stellen) for y in x]
    return float(round(float(x), stellen))


def aggregiere_ueb(labs):
    """labs: {Labyrinth: Zeilen aus lab_ueb}. Rückgabe: Tabellen je (Belohnung, Startwert) und der Vergleich mit dem harten Ausschluss."""
    nr = sorted(labs)
    alle = [z for i in nr for z in labs[i]]
    idx = {k: j for j, k in enumerate(KS)}
    out = {}
    for bel in BELS:
        out[bel] = {}
        for q0 in C.Q0_WERTE:
            lm = np.array([lab_mittel(labs[i], bel, q0) for i in nr])                   # (60, 11)
            u = np.array([z["ueb"][bel, q0] for z in alle])                              # (1680, 11)
            konv = u[:, idx["konv"]]
            abd = np.array([z["abd"] for z in alle])
            d = dict(
                lab_mittel=_r(lm, 6),
                mittel=_r(lm.mean(axis=0)), se=_r([_se(lm[:, j]) for j in range(len(KS))]),
                median_konv=_r(np.median(konv)), min_konv=_r(konv.min()), max_konv=_r(konv.max()),
                ueber=int((konv > 0.01).sum()), unter=int((konv < -0.01).sum()),
                ueber_lab=len({i for i in nr for z in labs[i] if z["ueb"][bel, q0][idx["konv"]] > 0.01}),
                unter_lab=len({i for i in nr for z in labs[i] if z["ueb"][bel, q0][idx["konv"]] < -0.01}),
                null_exakt=int((np.abs(konv) <= 1e-9).sum()), max_abs_konv=_r(np.abs(konv).max(), 12),
                pearson=(None if konv.std() < 1e-12 else _r(np.corrcoef(konv, 1.0 - abd)[0, 1])),
                wachstum=dict(
                    lab_20_50=int(((lm[:, idx[50]] - lm[:, idx[20]]) > TOL_WACHSTUM).sum()),
                    lab_20_300=int(((lm[:, idx[300]] - lm[:, idx[20]]) > TOL_WACHSTUM).sum()),
                    lab_300_konv=int(((lm[:, idx["konv"]] - lm[:, idx[300]]) > TOL_WACHSTUM).sum()),
                    lab_fallend_1_10=int(((lm[:, idx[10]] - lm[:, idx[1]]) < -TOL_WACHSTUM).sum()),
                    lab_steigend_10_20=int(((lm[:, idx[20]] - lm[:, idx[10]]) > TOL_WACHSTUM).sum()),
                    ds_20_50=int(((u[:, idx[50]] - u[:, idx[20]]) > TOL_WACHSTUM).sum()),
                    ds_20_50_groesste=_r((u[:, idx[50]] - u[:, idx[20]]).max()),
                    ds_irgendwo=int((np.diff(u, axis=1) > TOL_WACHSTUM).any(axis=1).sum()),
                    ds_konv_50=int((np.abs(u[:, idx["konv"]] - u[:, idx[50]]) > TOL_WACHSTUM).sum()),
                ),
                zellen_konv={art: _r([np.mean([z["ueb"][bel, q0][idx["konv"]] for z in alle if z["art"] == art and z["N"] == n_ueb]) for n_ueb in C.NS]) for art in C.ARTEN},
                zellen_se={art: _r([_se([z["ueb"][bel, q0][idx["konv"]] for z in alle if z["art"] == art and z["N"] == n_ueb]) for n_ueb in C.NS]) for art in C.ARTEN},
                gap_mittel=_r(np.mean([z["gap"][bel, q0] for z in alle])),
            )
            klassen = []
            for lo, hi in KLASSEN:
                sel = [(i, z) for i in nr for z in labs[i] if lo <= z["abd"] < hi]
                if not sel:
                    continue
                je_lab = {}
                for i, z in sel:
                    je_lab.setdefault(i, []).append(z["ueb"][bel, q0][idx["konv"]])
                m = [np.mean(v) for v in je_lab.values()]
                klassen.append(dict(von=lo, bis=hi, mittel=_r(np.mean(m)), se=_r(_se(m)), datensaetze=len(sel), labyrinthe=len(je_lab)))
            d["klassen"] = klassen
            out[bel][f"{q0:g}"] = d
    # max Q am Start bei Belohnung A, Startwert −100 (die Politik ist schon besser, während Q noch am Rand steht)
    q_start = []
    for k in (1, 5, 10, 20, "konv"):
        j = idx[k]
        q = np.array([z["qstart"]["A", -100.0][j] for z in alle])
        u = np.array([z["ueb"]["A", -100.0][j] for z in alle])
        q_start.append(dict(k=k, qstart=_r(q.mean()), wert_pi=_r((q - u).mean()), am_rand=int((np.abs(q + 100.0) < 1e-6).sum()), von=len(alle)))
    hart = [(i, z["hart"], z) for i in nr for z in labs[i]]
    diff = np.array([abs(h["gap_start"] - h["gap_hart"]) for _, h, _ in hart])
    verschieden = [j for j in range(len(hart)) if diff[j] > TOL_GAP]
    ab = np.array([[z["gap"]["A", -100.0], z["gap"]["B", 0.0]] for z in alle])
    vergleich = dict(
        datensaetze=len(hart), qdiff_max=float(f"{max(h['qdiff'] for _, h, _ in hart):.3e}"),
        gap_gleich=int(len(hart) - len(verschieden)), gap_verschieden=len(verschieden),
        gap_verschieden_1e5=int((diff > 1e-5).sum()), labyrinthe_verschieden=len({hart[j][0] for j in verschieden}),
        verschieden_nach_rand=int(sum(1 for j in verschieden if hart[j][1]["anders"] == hart[j][1]["rand"])),
        politik_anders=int(sum(1 for _, h, _ in hart if h["anders"] > 0)),
        politik_anders_gap_gleich=int(sum(1 for j, (_, h, _) in enumerate(hart) if h["anders"] > 0 and diff[j] <= TOL_GAP)),
        gap_start_mittel=_r(np.mean([h["gap_start"] for _, h, _ in hart])), gap_hart_mittel=_r(np.mean([h["gap_hart"] for _, h, _ in hart])),
        verschieden_nach_art={a: int(sum(1 for j in verschieden if hart[j][2]["art"] == a)) for a in C.ARTEN},
        verschieden_nach_n={str(n_ueb): int(sum(1 for j in verschieden if hart[j][2]["N"] == n_ueb)) for n_ueb in C.NS},
        je_lab_verschieden=[int(sum(1 for j in verschieden if hart[j][0] == i)) for i in nr],
        a_gleich_b=int((np.abs(ab[:, 0] - ab[:, 1]) <= 1e-9).sum()),
    )
    return dict(labyrinthe=list(nr), k=list(KS), werte=out, qstart_A_pessimist=q_start, hart=vergleich)


# ---------------------------------------------------------------- jedes k (auch zwischen den Stützpunkten)
K_LANG = 1200                        # nur ohne Schrittkosten und Startwert −100 wird so weit iteriert
TOL_LANG = 0.05                      # „höchstens so weit neben dem Fixpunkt“


def ueb_reihe(inst, snaps, ks, prio, merker):
    """Überschätzung der Schnappschüsse; der wahre Wert einer Politik wird nur einmal gerechnet (merker: Politik -> Wert)."""
    werte, ueb = [], []
    for k in ks:
        Q = snaps[k]
        pi = L.politik_aus_q(Q, prio)
        schluessel = pi.tobytes()
        if schluessel not in merker:
            merker[schluessel] = inst.wert(pi)
        werte.append(merker[schluessel])
        ueb.append(L.startwert(inst, Q) - merker[schluessel])
    return ueb, werte


def lab_fein(lab, p):
    """Ein Labyrinth: Überschätzung je k = 1, 2, ... (Mittel über die 28 Datensätze); dazu Zählungen zum Startwert −100 und zu Zellen ohne Beleg."""
    inst = L.Inst(C.ZEILEN, lab, p)
    I = belohnungen(inst)
    seed = C.seed_mess(lab)
    prio = L.prioritaet(inst, seed)
    summe, zaehl = {}, dict(k10_am_rand=0, k10_ueber_rand=0, k10_besser_als_k1=0, saetze_mit_leeren=0, leere_zellen=0)
    for art in C.ARTEN:
        Dmax = L.daten(inst, art, max(C.NS), seed)
        for n_ueb in C.NS:
            M = zaehlmodelle(I, L.kuerze(Dmax, n_ueb))
            leer = int(((M["A"]["n"].sum(axis=1) == 0) & ~inst.welt.endzustand).sum())
            zaehl["saetze_mit_leeren"] += leer > 0
            zaehl["leere_zellen"] += leer
            for bel in BELS:
                merker = {}
                for q0 in C.Q0_WERTE:
                    bis = K_LANG if (bel == "B" and q0 == -100.0) else C.K_MAX
                    ks = range(1, bis + 1)
                    snaps = L.fitted_q(I[bel], M[bel], q0=q0, snaps=set(ks))["snaps"]
                    ueb, werte = ueb_reihe(I[bel], snaps, ks, prio, merker)
                    summe[bel, q0] = summe.get((bel, q0), 0.0) + np.array(ueb)
                    if bel == "A" and q0 == -100.0:
                        zaehl["k10_am_rand"] += abs(L.startwert(I[bel], snaps[10]) + 100.0) < 1e-6
                        zaehl["k10_ueber_rand"] += werte[9] > -100.0 + 1e-9
                        zaehl["k10_besser_als_k1"] += werte[9] > werte[0] + 1e-9
    n_saetze = len(C.ARTEN) * len(C.NS)
    return dict(mittel={k: v / n_saetze for k, v in summe.items()}, zaehl={k: int(v) for k, v in zaehl.items()}, saetze=n_saetze)


def aggregiere_fein(labs):
    """Mittel über die Labyrinthe je k; Zählungen als Summen über alle Datensätze."""
    nr = sorted(labs)
    mittel = {bel: {} for bel in BELS}
    for bel in BELS:
        for q0 in C.Q0_WERTE:
            mittel[bel][f"{q0:g}"] = np.mean([labs[i]["mittel"][bel, q0] for i in nr], axis=0)
    zaehl = {k: int(sum(labs[i]["zaehl"][k] for i in nr)) for k in labs[nr[0]]["zaehl"]}
    zaehl["datensaetze"] = int(sum(labs[i]["saetze"] for i in nr))
    # der lange Lauf ohne Schrittkosten: ab welchem k bleibt das Mittel höchstens TOL_LANG neben dem letzten Wert (dem Fixpunkt)?
    lm = np.array([labs[i]["mittel"]["B", -100.0] for i in nr])
    m = lm.mean(axis=0)
    ab_k = K_LANG
    while ab_k > 1 and abs(m[ab_k - 2] - m[-1]) <= TOL_LANG:
        ab_k -= 1
    lang = dict(ab_k=int(ab_k), ende=_r(m[-1]), lab_nach_300=int(((lm[:, -1] - lm[:, C.K_MAX - 1]) > TOL_WACHSTUM).sum()))
    return dict(mittel={bel: {q: _r(v[: C.K_MAX], 4) for q, v in d.items()} for bel, d in mittel.items()}, lang=lang, zaehl=zaehl)


# ---------------------------------------------------------------- lineare Näherung
def lab_lin(lab, p, k_max=C.K_MAX):
    inst = L.Inst(C.ZEILEN, lab, p)
    seed = C.seed_mess(lab)
    prio = L.prioritaet(inst, seed)
    Phis = {m: N_.merkmale(inst, m) for m in ("onehot+pos", "pos")}
    zeilen = []
    for art in C.ARTEN:
        Dmax = L.daten(inst, art, max(C.NS), seed)
        for n_ueb in C.NS:
            M = L.zaehlmodell(inst, L.kuerze(Dmax, n_ueb))
            abd = L.abdeckung(inst, M["n"])
            for m, lam in VARIANTEN:
                r = N_.lineare_fqi(inst, M, Phis[m], lam, k_max)
                z = dict(art=art, N=n_ueb, abd=abd, merkmale=m, lam=lam, div=bool(r["divergiert"]), k_div=r["k_div"])
                if not r["divergiert"]:
                    pi = L.politik_aus_q(r["Q"], prio)
                    z["maxq"] = float(np.abs(r["Q"]).max())
                    z["ueb"] = float(r["Q"][inst.welt.start].max()) - inst.wert(pi)
                    z["gap"] = float(inst.gap(pi))
                zeilen.append(z)
    return zeilen


def aggregiere_lin(labs, k_max=C.K_MAX):
    nr = sorted(labs)
    out = {}
    for m, lam in VARIANTEN:
        sel = {i: [z for z in labs[i] if z["merkmale"] == m and z["lam"] == lam] for i in nr}
        alle = [z for i in nr for z in sel[i]]
        div = [z for z in alle if z["div"]]
        anteil_lab = np.array([np.mean([z["div"] for z in sel[i]]) for i in nr])
        d = dict(
            datensaetze=len(alle), divergiert=len(div), anteil=_r(len(div) / len(alle)),
            anteil_lab=_r(anteil_lab), anteil_lab_mittel=_r(anteil_lab.mean()), anteil_lab_se=_r(_se(anteil_lab)),
            lab_min=_r(anteil_lab.min()), lab_max=_r(anteil_lab.max()), labyrinthe_mit=int((anteil_lab > 0).sum()), labyrinthe_alle=int((anteil_lab >= 1).sum()),
            bis_k=_r([sum(1 for z in div if z["k_div"] <= k) / len(alle) for k in range(1, k_max + 1)]),
            nach_art={a: _r(np.mean([z["div"] for z in alle if z["art"] == a])) for a in C.ARTEN},
            nach_n={str(n_ueb): _r(np.mean([z["div"] for z in alle if z["N"] == n_ueb])) for n_ueb in C.NS},
            nach_abdeckung=[dict(von=lo, bis=hi, anteil=_r(np.mean([z["div"] for z in alle if lo <= z["abd"] < hi])),
                                 datensaetze=sum(1 for z in alle if lo <= z["abd"] < hi))
                            for lo, hi in KLASSEN if any(lo <= z["abd"] < hi for z in alle)],
        )
        rest = [z for z in alle if not z["div"]]
        if rest:
            je_lab = [np.mean([z["ueb"] for z in sel[i] if not z["div"]]) for i in nr if any(not z["div"] for z in sel[i])]
            d["rest"] = dict(datensaetze=len(rest), ueb_median=_r(np.median([z["ueb"] for z in rest])), ueb_mittel_lab=_r(np.mean(je_lab), 3),
                             ueb_se_lab=_r(_se(je_lab), 3), gap_mittel=_r(np.mean([z["gap"] for z in rest])),
                             nahe_schranke=int(sum(1 for z in rest if 1e5 <= z["maxq"] <= C.SCHRANKE)))
        out[f"{m}|{lam:g}"] = d
    return out


# ---------------------------------------------------------------- Kontrolle zur Auswahl (Startwert −100, Belohnung A)
def modellwert(inst, M, pi):
    """Wert von pi am Start im Zählmodell, unbelegte Paare als Endzustand mit Wert −100; dazu, ob vom Start aus KEIN solches Paar erreichbar ist."""
    V, _ = L.fqe(inst, M, pi, unseen="falle")
    end = inst.welt.endzustand
    n = M["n"]
    start = inst.welt.start
    gesehen, stapel = {start}, [start]
    while stapel:
        s = stapel.pop()
        if end[s]:
            continue
        if n[s, pi[s]] < 1:
            return float(V[start]), False
        for s2 in np.flatnonzero(M["P"][s, pi[s]] > 0):
            if int(s2) not in gesehen:
                gesehen.add(int(s2))
                stapel.append(int(s2))
    return float(V[start]), True


def lab_kontrolle(lab, p):
    """Gierig: Modellwert der gelernten Politik in denselben Daten minus ihr wahrer Wert. Fest: die wahre optimale Politik in denselben Daten minus V*.
    Zweit: die gelernte Politik im Modell unabhängiger Zweitdaten (Zufalls-Seed 7 · Labyrinth + 11) minus ihr wahrer Wert."""
    inst = L.Inst(C.ZEILEN, lab, p)
    seed, seed2 = C.seed_mess(lab), C.seed_zweit(lab)
    prio = L.prioritaet(inst, seed)
    zeilen = []
    for art in C.ARTEN:
        Dmax, D2max = L.daten(inst, art, max(C.NS), seed), L.daten(inst, art, max(C.NS), seed2)
        for n_ueb in C.NS:
            M = L.zaehlmodell(inst, L.kuerze(Dmax, n_ueb))
            M2 = L.zaehlmodell(inst, L.kuerze(D2max, n_ueb))
            pi, Q = L.fixpunkt(inst, M, prio, inst.vmin)
            v_pi = inst.wert(pi)
            qmax = float(Q[inst.welt.start].max())
            vm, x0g = modellwert(inst, M, pi)
            vf, x0f = modellwert(inst, M, inst.pistar)
            vs, x0s = modellwert(inst, M2, pi)
            zeilen.append(dict(art=art, N=n_ueb, gierig=qmax - v_pi, fest=vf - inst.vstar, zweit=vs - v_pi, x0g=x0g, x0f=x0f, x0s=x0s, pruef=abs(vm - qmax)))
    return zeilen


def aggregiere_kontrolle(labs):
    nr = sorted(labs)
    out = {}

    def mittel(filter_, feld):
        je = [np.mean([z[feld] for z in labs[i] if filter_(z)]) for i in nr if any(filter_(z) for z in labs[i])]
        return dict(mittel=_r(np.mean(je)), se=_r(_se(je)), datensaetze=int(sum(1 for i in nr for z in labs[i] if filter_(z))), labyrinthe=len(je))

    alle = lambda z: z["x0g"] and z["x0f"] and z["x0s"]                                              # noqa: E731
    out["alle_drei"] = {f: mittel(alle, f) for f in ("gierig", "fest", "zweit")}
    out["je_groesse"] = {"gierig": mittel(lambda z: z["x0g"], "gierig"), "fest": mittel(lambda z: z["x0f"], "fest"), "zweit": mittel(lambda z: z["x0s"], "zweit")}
    out["n50000"] = {f: _r(np.mean([z[f] for i in nr for z in labs[i] if z["N"] == 50000 and z[x]])) for f, x in (("gierig", "x0g"), ("fest", "x0f"), ("zweit", "x0s"))}
    out["pruefung_modellwert_max"] = float(f"{max(z['pruef'] for i in nr for z in labs[i]):.3e}")
    return out


# ---------------------------------------------------------------- Beschränkung τ (mit dem wahren gap abgestimmt)
def lab_tau(lab, p, abstimm=False):
    """gap je Datensatz für τ in TAUS; für die Mess-Labyrinthe dazu Batch-Q(0) und Verhaltensklonen."""
    inst = L.Inst(C.ZEILEN, lab, p)
    seed = (C.seed_abstimm if abstimm else C.seed_mess)(lab)
    prio = L.prioritaet(inst, seed)
    zeilen = []
    for art in C.ARTEN:
        Dmax = L.daten(inst, art, max(C.NS), seed)
        for n_ueb in C.NS:
            D = L.kuerze(Dmax, n_ueb)
            M = L.zaehlmodell(inst, D)
            z = dict(art=art, N=n_ueb, abd=L.abdeckung(inst, M["n"]))
            z["tau"] = [float(inst.gap(L.plane(inst, M, prio, t, 0.0, "falle")[0])) for t in C.TAUS]
            if not abstimm:
                z["bq0"] = float(inst.gap(L.plane(inst, M, prio)[0]))
                z["klonen"] = float(inst.gap(L.klonen(inst, D, prio)))
            zeilen.append(z)
    return zeilen


def aggregiere_tau(abstimm, mess):
    """τ je Zelle (Datenart, N) auf den Abstimm-Labyrinthen gewählt (kleinstes τ innerhalb 1e-9 des besten Mittels), auf den Mess-Labyrinthen gemessen."""
    nr = sorted(mess)
    zellen, klassen_daten = [], []
    zaehler = {v: [0, 0, 0] for v in ("bq0", "tau1", "klonen", "fest1_bq0")}   # besser, gleich, schlechter

    def einordnen(name, d):
        md, se = float(d.mean()), _se(d)
        zaehler[name][1 if (abs(md) < 0.005 or abs(md) < 2 * se) else (0 if md < 0 else 2)] += 1

    for art in C.ARTEN:
        for n_ueb in C.NS:
            sel = lambda labs, i: next(z for z in labs[i] if z["art"] == art and z["N"] == n_ueb)         # noqa: E731
            ab = np.array([sel(abstimm, i)["tau"] for i in sorted(abstimm)])
            m_ab = ab.mean(axis=0)
            best = int(np.flatnonzero(m_ab <= m_ab.min() + 1e-9)[0])
            diff_zu_bestem = ab - ab[:, [best]]
            eindeutig = all(diff_zu_bestem[:, j].mean() > 2 * _se(diff_zu_bestem[:, j]) for j in range(len(C.TAUS)) if j != best)
            me = [sel(mess, i) for i in nr]
            tm = np.array([z["tau"] for z in me])
            stern = tm[:, best]
            vergleich = {"bq0": np.array([z["bq0"] for z in me]), "tau1": tm[:, 0], "klonen": np.array([z["klonen"] for z in me])}
            for name, w in vergleich.items():
                einordnen(name, stern - w)
            einordnen("fest1_bq0", tm[:, 0] - vergleich["bq0"])        # das feste τ = 1, ohne jede Abstimmung
            zellen.append(dict(art=art, N=n_ueb, tau_stern=int(C.TAUS[best]), eindeutig=bool(eindeutig), gap_stern=_r(stern.mean()),
                               gap_tau=_r(tm.mean(axis=0)), se_tau=_r([_se(tm[:, j]) for j in range(len(C.TAUS))]),
                               gap_bq0=_r(vergleich["bq0"].mean()), gap_klonen=_r(vergleich["klonen"].mean())))
            for i, z in zip(nr, me):
                klassen_daten.append((z["abd"], z["tau"][best], z["bq0"]))
    klassen = []
    for lo, hi in KLASSEN:
        sel = [(t, b) for a, t, b in klassen_daten if lo <= a < hi]
        if sel:
            klassen.append(dict(von=lo, bis=hi, gap_stern=_r(np.mean([t for t, _ in sel])), gap_bq0=_r(np.mean([b for _, b in sel])), datensaetze=len(sel)))
    return dict(zellen=zellen, vergleich=zaehler, klassen=klassen,
                eindeutig=int(sum(1 for z in zellen if z["eindeutig"])),
                lab_tau_mess={str(i): [[_r(v) for v in z["tau"]] for z in mess[i]] for i in nr[:1]})


# ---------------------------------------------------------------- Laden
@lru_cache(maxsize=1)
def lade_tabelle(pfad=TABELLE):
    return json.loads(Path(pfad).read_text(encoding="utf-8"))
