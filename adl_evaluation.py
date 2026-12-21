"""Live-Rechnung der App für eine Welt und die Urteilsfunktionen (reine Funktionen: Zahlen hinein, (Art, Text) heraus).

Überschätzung = max_a Q(Start, a) − V_pi(Start): was das Zählmodell der gelernten gierigen Politik verspricht, minus ihr wahrer Wert (exakt), in
Belohnungseinheiten. gap = (V*(Start) − V_pi(Start)) / (V*(Start) − V_Zufall(Start)): 0 optimal, 1 so schlecht wie die Zufallspolitik, über 1 schlechter."""

from dataclasses import dataclass

import numpy as np

import adl_constants as C
import adl_messung as Me
import adl_naeherung as Nae
import rw_logdaten as L

EINE_EINHEIT = 1.0              # ab diesem Betrag nennt das Urteil eine Über- oder Unterschätzung
NAH = 0.05                      # „praktisch“ gleich: Abweichung höchstens 0,05 (Belohnungseinheiten)
GAP_GUT = 0.05                  # darunter: fast optimal
GAP_SPRUNG = 0.05               # ab diesem gap-Unterschied: besser bzw. schlechter


@dataclass
class Welt:
    """Alles, was zu einer Welt und einem Datensatz gehört."""
    inst: dict                  # {"A": Inst, "B": Inst}
    M: dict                     # {"A": Zählmodell, "B": Zählmodell}
    D: dict
    prio: np.ndarray
    abdeckung: float
    n_uebergaenge: int
    zustaende: int


def live_welt(welt_seed, p, art, n, dseed):
    inst = L.Inst(C.ZEILEN, int(welt_seed), float(p))
    I = Me.belohnungen(inst)
    D = L.daten(inst, art, int(n), int(dseed))
    M = Me.zaehlmodelle(I, D)
    return Welt(inst=I, M=M, D=D, prio=L.prioritaet(inst, int(dseed)), abdeckung=L.abdeckung(inst, M["A"]["n"]), n_uebergaenge=int(D["N"]), zustaende=inst.S)


def verlauf(welt, bel, q0, k_max=C.K_MAX):
    """Überschätzung nach k = 1 .. k_max Iterationen und am Fixpunkt (exakt über das Ersatz-MDP), dazu die gelernte Politik und der gap."""
    inst, M, prio = welt.inst[bel], welt.M[bel], welt.prio
    snaps = L.fitted_q(inst, M, q0=q0, snaps=set(range(1, k_max + 1)))["snaps"]
    ueb = np.array([L.ueberschaetzung(inst, snaps[k], prio) for k in range(1, k_max + 1)])
    pi, Q = L.fixpunkt(inst, M, prio, q0)
    return dict(ueb=ueb, konv=L.ueberschaetzung(inst, Q, prio), qstart=float(Q[inst.welt.start].max()), pi=pi, Q=Q,
                wert=inst.wert(pi), gap=float(inst.gap(pi)), n=M["n"])


def gap_tau(welt, tau):
    """gap und Politik mit τ: Paare mit weniger als τ Belegen zählen mit dem Wert der unteren Schranke (kein harter Ausschluss: bei Gleichstand wählbar)."""
    inst, M = welt.inst["A"], welt.M["A"]
    pi = L.plane(inst, M, welt.prio, int(tau), 0.0, "falle")[0]
    return float(inst.gap(pi)), pi


def gap_batch_q0(welt):
    inst, M = welt.inst["A"], welt.M["A"]
    return float(inst.gap(L.plane(inst, M, welt.prio)[0]))


def gap_klonen(welt):
    inst = welt.inst["A"]
    return float(inst.gap(L.klonen(inst, welt.D, welt.prio)))


def naeherung(welt, merkmale, k):
    """Lineare Fitted Q Iteration bis C.K_MAX; dazu, falls bis k nicht divergiert, gap und Überschätzung der Iterierten k."""
    inst, M = welt.inst["A"], welt.M["A"]
    r = Nae.lineare_fqi(inst, M, Nae.merkmale(inst, merkmale), C.LAMBDA_LIN, C.K_MAX, snaps={int(k)})
    ergebnis = dict(maxq=r["maxq"], divergiert=r["divergiert"], k_div=r["k_div"], k=int(k), gap=None, ueb=None)
    if int(k) in r["snaps"]:
        Q = r["snaps"][int(k)]
        pi = L.politik_aus_q(Q, welt.prio)
        ergebnis["gap"] = float(inst.gap(pi))
        ergebnis["ueb"] = float(Q[inst.welt.start].max()) - inst.wert(pi)
    return ergebnis


def hart(welt):
    return Me.harter_vergleich(welt.inst["A"], welt.M["A"], welt.prio)


# ---------------------------------------------------------------- Zahlen für die Texte
def zahl(x, stellen=2):
    """Dezimalkomma und echtes Minuszeichen; -0,00 wird zu 0,00."""
    if round(float(x), stellen) == 0:
        x = 0.0
    return f"{float(x):.{stellen}f}".replace(".", ",").replace("-", "−")


def mit_vorzeichen(x, stellen=2):
    s = zahl(x, stellen)
    return s if s.startswith("−") or round(float(x), stellen) == 0 else "+" + s


def tausend(n):
    return f"{int(n):,}".replace(",", " ")


# ---------------------------------------------------------------- Urteile
def verdict_ueberschaetzung(konv):
    if konv > EINE_EINHEIT:
        return ("warning", f"Die eigene Rechnung verspricht der gelernten Politik am Start {zahl(konv)} mehr Ertrag, als sie wirklich bringt (Überschätzung {mit_vorzeichen(konv)}, in Belohnungseinheiten).")
    if konv < -EINE_EINHEIT:
        return ("info", f"Die eigene Rechnung verspricht der gelernten Politik am Start {zahl(-konv)} weniger Ertrag, als sie wirklich bringt (Überschätzung {mit_vorzeichen(konv)}).")
    return ("success", f"Die Schätzung der gelernten Politik am Start liegt nahe an ihrem wahren Wert (Überschätzung {mit_vorzeichen(konv)}, höchstens 1 Belohnungseinheit daneben).")


def verdict_saettigung(ueb, konv):
    """ueb: Überschätzung nach k = 1 .. len(ueb) Iterationen, konv: am Fixpunkt."""
    ab_50 = np.asarray(ueb[49:], dtype=float)
    groesste = float(np.abs(ab_50 - konv).max())
    if groesste <= NAH:
        return ("success", f"In dieser Welt ändert sich ab k = 50 praktisch nichts mehr: die Überschätzung liegt höchstens {zahl(NAH)} neben ihrem Grenzwert {mit_vorzeichen(konv)}.")
    ende = abs(float(ueb[-1]) - konv)
    text = f"In dieser Welt liegt die Überschätzung auch ab k = 50 noch bis zu {zahl(groesste)} neben dem Grenzwert {mit_vorzeichen(konv)}"
    text += f"; bei k = {len(ueb)} fehlen noch {zahl(ende)}." if ende > NAH else f"; bei k = {len(ueb)} ist er erreicht."
    return ("info", text)


def verdict_tau(tau, gap_t, gap_bq0):
    basis = f"gap {zahl(gap_t)} mit τ = {tau}, {zahl(gap_bq0)} mit Startwert 0 und ohne Beschränkung"
    if gap_t < GAP_GUT:
        return ("success", f"Mit τ = {tau} fährt der Roboter hier fast optimal ({basis}).")
    if gap_t < gap_bq0 - GAP_SPRUNG:
        return ("info", f"τ = {tau} hilft, löst die Welt aber nicht ({basis}).")
    if gap_t > gap_bq0 + GAP_SPRUNG:
        return ("warning", f"Hier schadet τ = {tau}: {basis}.")
    return ("warning", f"Hier hilft τ = {tau} nicht: {basis}. Mit anderem τ, mehr Daten oder anderer Datenart kann das anders sein.")


def verdict_gleich(v):
    """v: Ergebnis von adl_messung.harter_vergleich."""
    q = f"Q-Werte der belegten Paare stimmen überein (größter Unterschied {v['qdiff']:.0e})".replace(".", ",")
    if v["anders"] == 0:
        return ("success", f"Harter Ausschluss und Startwert −100 wählen in jedem Zustand dieselbe Richtung; {q}.")
    n = v["anders"]
    wo = "1 Zustand" if n == 1 else f"{n} Zuständen"
    if v["anders"] == v["rand"]:
        if abs(v["gap_start"] - v["gap_hart"]) <= Me.TOL_GAP:
            return ("info", f"In {wo} wählt der Startwert −100 eine unbelegte Richtung, weil sie mit der belegten am Rand −100 gleichauf steht; der gap bleibt {zahl(v['gap_start'], 3)}. {q}.")
        return ("info", f"In {wo} wählt der Startwert −100 eine unbelegte Richtung (Gleichstand am Rand −100): gap {zahl(v['gap_start'], 3)} gegen {zahl(v['gap_hart'], 3)} beim harten Ausschluss. {q}.")
    return ("warning", f"In {wo} weichen die Richtungen ab, nicht nur durch Gleichstände am Rand (gap {zahl(v['gap_start'], 3)} gegen {zahl(v['gap_hart'], 3)}). {q}.")


def verdict_divergenz(r, merkmale):
    name = "Position allein" if merkmale == "pos" else "Position + Zelle"
    if r["divergiert"] and r["k_div"] <= r["k"]:
        return ("error", f"Mit den Merkmalen „{name}“ laufen die Werte hier davon: max |Q| übersteigt 1 000 000 bei k = {r['k_div']}.")
    if r["divergiert"]:
        return ("warning", f"Bei k = {r['k']} noch nicht, aber ab k = {r['k_div']} übersteigt max |Q| 1 000 000.")
    spaet = f"Bis k = {C.K_MAX} bleibt max |Q| unter 1 000 000 (höchstens {tausend(max(r['maxq']))})."
    if r["gap"] is None:
        return ("info", spaet)
    return ("info", f"{spaet} Nicht davongelaufen heißt nicht gut: bei k = {r['k']} ist die Überschätzung {mit_vorzeichen(r['ueb'])} und der gap {zahl(r['gap'])}.")
