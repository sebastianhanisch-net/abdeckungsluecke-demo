"""Die Mini-Instanz von Hand: ein Gang mit vier Zellen (Start links, Ziel rechts), kein Rutschen, γ = 0,9, jeder Schritt −1, der Schritt ins Ziel netto +1.

Fünf Übergänge in den Logdaten, also sind 5 von 12 Paaren (Zelle, Richtung) belegt: (0, Osten) → 1, (1, Osten) → 2, (2, Osten) → Ziel, (1, Westen) → 0,
(2, Norden) → 2. Derselbe Datensatz, nur der Startwert wechselt; die untere Schranke jedes Q ist −1 / (1 − 0,9) = −10."""

import numpy as np

import rw_logdaten as L
from rw_welt import AKTION_PFEILE, Belohnung, baue_welt

GAMMA = 0.9
STARTWERTE = (2.0, 0.0, -10.0)
UEBERGAENGE = ((0, 1, -1.0, 1), (1, 1, -1.0, 2), (2, 1, 1.0, 3), (1, 3, -1.0, 0), (2, 0, -1.0, 2))


def instanz():
    welt = baue_welt(np.zeros((1, 4), dtype=bool), p=0.0)
    return L.Inst(welt=welt, bel=Belohnung(schritt=-1.0, ziel=2.0, gamma=GAMMA))


def rechne(q0):
    """Zeile der Tabelle: Schätzung am Start, gelernte Richtungen, wahrer Wert, Überschätzung, gap (alle Werte exakt über das Ersatz-MDP)."""
    inst = instanz()
    daten = L.daten_aus_liste([tuple(u) for u in UEBERGAENGE])
    M = L.zaehlmodell(inst, daten)
    prio = L.prioritaet(inst, 424242)
    pi, Q = L.fixpunkt(inst, M, prio, q0)
    wert = inst.wert(pi)
    schaetzung = float(Q[inst.welt.start].max())
    return dict(q0=q0, schaetzung=schaetzung, wert=wert, ueberschaetzung=schaetzung - wert, gap=inst.gap(pi),
                richtungen="".join(AKTION_PFEILE[a] for a in pi[:3]))


def tabelle():
    return [rechne(q0) for q0 in STARTWERTE]
