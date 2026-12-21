"""Sätze der App, deren Zahlen aus der vorgerechneten Messreihe (adl_tabelle.json) stammen; reine Funktionen: Tabelle hinein, Text heraus."""

import adl_constants as C
from adl_evaluation import mit_vorzeichen, tausend, zahl

LABYRINTHE = 60
JE_P = 1680                                  # Datensätze je Rutschwahrscheinlichkeit: 60 Labyrinthe × 28
TOLERANZ = {"A": 0.5, "B": 0.05}             # „ändert sich praktisch nichts mehr“: höchstens so weit vom Grenzwert (Belohnungseinheiten)


def pk(p):
    return f"{p:g}"


def q0k(q0):
    return f"{q0:g}"


def p_text(p):
    return f"{p:g}".replace(".", ",")


def mittel_kurve(tabelle, p, bel, q0):
    """(Liste k = 1 .. K_MAX und 'konv', Liste Mittel über 60 Labyrinthe): jedes k einzeln, dazu der Fixpunkt."""
    t = tabelle["p"][pk(p)]
    konv = t["ueb"]["werte"][bel][q0k(q0)]["mittel"][-1]
    fein = t["fein"]["mittel"][bel][q0k(q0)]
    return list(range(1, len(fein) + 1)) + ["konv"], list(fein) + [konv]


def tiefster_stand(tabelle, p, bel, q0):
    """(k, Wert) des Tiefpunkts der Mittelwertkurve, wenn sie deutlich unter ihren Anfang und ihren Grenzwert fällt, sonst None."""
    ks, mittel = mittel_kurve(tabelle, p, bel, q0)
    j = min(range(len(mittel) - 1), key=lambda i: mittel[i])
    spiel = TOLERANZ[bel]
    if mittel[j] < mittel[0] - spiel and mittel[j] < mittel[-1] - spiel:
        return ks[j], mittel[j]
    return None


def ab_wann(ks, mittel, toleranz):
    """Kleinstes k, ab dem alle Mittel höchstens `toleranz` neben dem Wert am Fixpunkt (letzter Eintrag) liegen; None, wenn erst am Fixpunkt."""
    konv = mittel[-1]
    ab = None
    for k, m in zip(reversed(ks[:-1]), reversed(mittel[:-1])):
        if abs(m - konv) > toleranz:
            break
        ab = k
    return ab


def hinweis_mittel(tabelle, p, bel, q0):
    """Was die graue Kurve sagt: ab wann sich im Mittel praktisch nichts mehr ändert."""
    ks, mittel = mittel_kurve(tabelle, p, bel, q0)
    konv = mittel[-1]
    tol = TOLERANZ[bel]
    ab = ab_wann(ks, mittel, tol)
    basis = f"Mittel über {LABYRINTHE} Labyrinthe (je 28 Datensätze, Rutschen {p_text(p)})"
    tal = tiefster_stand(tabelle, p, bel, q0)
    unterwegs = f" Unterwegs fällt das Mittel bis {zahl(tal[1])} (bei k = {tal[0]})." if tal else ""
    if ab is not None:
        return (f"{basis}: ab k = {ab} liegt die Überschätzung höchstens {zahl(tol, 1 if tol >= 0.1 else 2)} neben ihrem Grenzwert {mit_vorzeichen(konv)}."
                f"{unterwegs} Diese eine Welt kann davon abweichen.")
    lang = tabelle["p"][pk(p)]["fein"]["lang"]
    if bel == "B" and q0 == -100.0:
        return (f"{basis}: hier steigt die Kurve noch über Hunderte Iterationen; erst ab k = {lang['ab_k']} liegt sie höchstens {zahl(tol)} neben ihrem Grenzwert "
                f"{mit_vorzeichen(konv)} (live wird nur bis k = {C.K_MAX} gerechnet).{unterwegs} Diese eine Welt kann davon abweichen.")
    return (f"{basis}: bis k = {C.K_MAX} ist der Grenzwert {mit_vorzeichen(konv)} noch nicht erreicht.{unterwegs} Diese eine Welt kann davon abweichen.")


def rutschen_werte(tabelle):
    """Überschätzung am Fixpunkt, Belohnung A, Startwert −100, Mittel je p."""
    return [tabelle["p"][pk(p)]["ueb"]["werte"]["A"]["-100"]["mittel"][-1] for p in C.P_WERTE]


def satz_rutschen(tabelle):
    w = rutschen_werte(tabelle)
    teile = ", ".join(f"{mit_vorzeichen(v)} bei Rutschen {p_text(p)}" for p, v in zip(C.P_WERTE, w))
    return (f"Überschätzung mit Startwert −100 (Mittel über {LABYRINTHE} Labyrinthe): {teile}. Mit Rutschen bleibt ein Rest: die Politik sucht sich aus, "
            "was die Daten zu günstig schätzen.")


def satz_tau_mittel(tabelle, p, art, n, tau):
    zelle = next(z for z in tabelle["p"][pk(p)]["tau"]["zellen"] if z["art"] == art and z["N"] == n)
    j = list(C.TAUS).index(tau)
    return (f"Im Mittel über {LABYRINTHE} Labyrinthe ({C.ART_NAMEN[art]}, {tausend(n)} Übergänge, Rutschen {p_text(p)}): gap {zahl(zelle['gap_tau'][j])} mit τ = {tau}, "
            f"{zahl(zelle['gap_bq0'])} mit Startwert 0 ohne Beschränkung, {zahl(zelle['gap_klonen'])} beim Nachahmen der Fahrten (Verhaltensklonen).")


def satz_hart(tabelle, p):
    h = tabelle["p"][pk(p)]["ueb"]["hart"]
    if h["gap_verschieden"] == 0:
        return (f"Gemessen an {tausend(h['datensaetze'])} Datensätzen (Rutschen {p_text(p)}): der gap ist mit Startwert −100 und mit hartem Ausschluss in allen "
                "Datensätzen gleich.")
    nur_rand = "in allen davon" if h["verschieden_nach_rand"] == h["gap_verschieden"] else f"in {tausend(h['verschieden_nach_rand'])} davon"
    return (f"Gemessen an {tausend(h['datensaetze'])} Datensätzen (Rutschen {p_text(p)}): der gap ist mit Startwert −100 und mit hartem Ausschluss in "
            f"{tausend(h['gap_gleich'])} gleich und in {tausend(h['gap_verschieden'])} verschieden; {nur_rand} weichen die Richtungen nur in Zuständen ab, "
            "die am Rand −100 gleichauf stehen.")


def satz_anteil(tabelle, p):
    lin = tabelle["p"][pk(p)]["lin"]
    pos, hot = lin["pos|0.001"], lin["onehot+pos|0.001"]
    return (f"Anteil davongelaufener Datensätze bis k = {C.K_MAX} (Rutschen {p_text(p)}, {tausend(pos['datensaetze'])} Datensätze): Position allein "
            f"{tausend(pos['divergiert'])} ({round(100 * pos['anteil'])} %), Position + Zelle {tausend(hot['divergiert'])} ({round(100 * hot['anteil'])} %).")
