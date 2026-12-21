"""Feste Annahmen, Reglergrenzen, Voreinstellungen und Farben der Demo „Die Lücke in den Logdaten“ (abdeckungsluecke-demo, Präfix adl_)."""

# --- Das Vehikel (feste Annahmen; alle Zahlen der Demo gelten nur dafür) -------------------------------------------------------------------------
ZEILEN = 8                              # Raster 8 × 8 (Lagerroboter, Regale 22 %, Rutschregel „quer“)
P_WERTE = (0.0, 0.1, 0.2)               # Rutschen
ARTEN = ("zufall", "experte", "mix", "schlecht")
ART_NAMEN = {"zufall": "Zufallsfahrten", "experte": "Experte (20 % Zufall)", "mix": "Mischung (je Fahrt Experte oder Zufall)", "schlecht": "Experte mit Fehlern"}
NS = (500, 1000, 2000, 5000, 10000, 20000, 50000)   # Übergänge im Datensatz (Zähleinheit)
BEL_NAMEN = {"A": "mit Schrittkosten", "B": "ohne Schrittkosten"}
BEL_LANG = {"A": "Schritt −1, Ziel +10 (netto +9)", "B": "Schritt 0, Ziel +10"}
V_MIN = {"A": -100.0, "B": 0.0}         # untere Schranke jedes Q (−1 / (1 − 0,99) bzw. 0)
Q0_WERTE = (10.0, 0.0, -100.0)          # Startwert für Unbelegtes
Q0_NAMEN = {"A": {10.0: "Optimist (+10)", 0.0: "Nullwert (0)", -100.0: "Pessimist (−100, untere Schranke)"},
            "B": {10.0: "Optimist (+10)", 0.0: "Nullwert (0, hier untere Schranke)", -100.0: "−100 (hier keine Schranke)"}}
TAUS = (1, 2, 3, 5, 10, 20, 50)         # Mindestzahl Belege je Paar
SNAPS = (1, 2, 3, 5, 10, 20, 50, 100, 200, 300)     # Schnappschüsse der Messreihe (dazu „konvergiert“)
K_MAX = 300                             # so weit wird live und in der Messreihe iteriert
SCHRANKE = 1e6                          # Divergenzmarke der Näherung: max |Q| > 1e6
LAMBDA_LIN = 1e-3                       # Ridge-Regularisierung der linearen Näherung (in der App)
MERKMALE = ("pos", "onehot+pos")
MERKMAL_NAMEN = {"pos": "Position allein (6 Merkmale je Richtung)", "onehot+pos": "Position + Zelle (eigenes Merkmal je Paar)"}

# --- Messreihe (vorgerechnet, adl_tabelle.json) -----------------------------------------------------------------------------------------------------
MESS = tuple(range(100, 160))           # 60 Mess-Labyrinthe
ABSTIMM = tuple(range(2000, 2030))      # 30 Abstimm-Labyrinthe (nur für das abgestimmte τ)


def seed_mess(lab):
    return 7 * lab + 1


def seed_zweit(lab):
    return 7 * lab + 11


def seed_abstimm(lab):
    return 7 * lab + 3


# --- Regler ---------------------------------------------------------------------------------------------------------------------------------------
SEED_MIN, SEED_MAX = 0, 99999
DEFAULT_WELT = 908
DEFAULT_DATENSEED = 3001
DEFAULT_P = 0.1
DEFAULT_ART = "experte"
DEFAULT_N = 20000
DEFAULT_Q0 = 0.0
DEFAULT_BEL = "A"
DEFAULT_TAU = 1
DEFAULT_MERKMALE = "pos"
DEFAULT_K = 300

# --- Voreinstellungen (Schnellstart) -----------------------------------------------------------------------------------------------------------------
# welt, p, art, n, dseed. Welt 908 ist nach ihrem Ergebnis ausgesucht (Beispiel, keine Messung); Welt 905 ebenso: bei Rutschen 0,1, Protokoll-Seed 3001
# und der festen Vorrangregel der kleinste Welt-Seed ab 900 mit mindestens +10 Überschätzung bei Startwert −100 und 2 000 Zufallsfahrten. Mit anderem
# Protokoll-Seed kann der Rest verschwinden.
PRESETS = {
    "Experte, viele Daten": dict(welt=908, p=0.1, art="experte", n=20000, dseed=3001),
    "Rest trotz Pessimist": dict(welt=905, p=0.1, art="zufall", n=2000, dseed=3001, q0=-100.0, bel="A"),     # setzt auch Reiter 1
    "Zufallsfahrten, zu wenig": dict(welt=908, p=0.1, art="zufall", n=2000, dseed=3001),
    "Zufallsfahrten, genug": dict(welt=908, p=0.1, art="zufall", n=10000, dseed=3001),
    "Ohne Rutschen": dict(welt=908, p=0.0, art="experte", n=20000, dseed=3001),
}
PRESET_HELP = {
    "Experte, viele Daten": "Welt 908 (nach ihrem Ergebnis ausgesucht), 20 000 Übergänge eines Experten: trotzdem ist rund ein Drittel aller Paare (Zelle, Richtung) nie gefahren worden.",
    "Rest trotz Pessimist": "Welt 905 (ebenfalls ausgesucht), 2 000 Zufallsübergänge, Startwert −100: auch der Pessimist überschätzt hier. Mit anderem "
                            "Protokoll-Zufalls-Seed kann der Rest verschwinden.",
    "Zufallsfahrten, zu wenig": "Welt 908, 2 000 Zufallsübergänge: hier hilft auch τ = 1 (nie Belegtes zählt −100) nicht.",
    "Zufallsfahrten, genug": "Welt 908, 10 000 Zufallsübergänge: mit Startwert 0 oder −100 und mit τ bis 2 ist die Welt gelöst.",
    "Ohne Rutschen": "Welt 908 ohne Rutschen: mit dem Startwert −100 gibt es keine Überschätzung.",
}

# --- Farben ---------------------------------------------------------------------------------------------------------------------------------------
FARBE_Q0 = {10.0: "#d62728", 0.0: "#ff7f0e", -100.0: "#1f77b4"}
FARBE_MITTEL = "#7f7f7f"
FARBE_UNBELEGT = "rgba(214, 39, 40, 0.55)"
FARBE_BELEGT = "rgba(31, 119, 180, 0.10)"
FARBE_WAND = "#555555"
FARBE_TAU = "#2ca02c"
FARBE_MERKMAL = {"pos": "#d62728", "onehot+pos": "#1f77b4"}
