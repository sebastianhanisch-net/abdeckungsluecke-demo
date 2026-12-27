# Die Lücke in den Logdaten: was der Startwert daraus macht – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-abdeckungsluecke-demo.streamlit.app/)** · [GitHub](https://github.com/sebastianhanisch-net/abdeckungsluecke-demo)

Teil der Reihe „Offline-Reinforcement-Learning“: [Aus Logdaten lernen](https://github.com/sebastianhanisch-net/logdaten-lernen-demo), [Misstrauen gegen Lücken](https://github.com/sebastianhanisch-net/pessimismus-offline-demo), [Eine Politik prüfen, ohne sie zu fahren](https://github.com/sebastianhanisch-net/politik-ohne-test-demo) und [Kopieren oder die Belohnung lesen?](https://github.com/sebastianhanisch-net/datenqualitaet-offline-demo).

## Worum geht es

Ein Lagerroboter soll allein aus alten Fahrtprotokollen lernen, wie er zum Ziel kommt. Viele Richtungen wurden in manchen Zellen **nie gefahren**. Was nimmt er über sie an? Diese Annahme ist eine einzige Zahl, der **Startwert** für Unbelegtes, und sie entscheidet mit, wie sehr sich die gelernte Politik **überschätzt**: wie viel mehr Ertrag die eigene Rechnung am Start verspricht, als die Politik wirklich bringt.

## Modell

* **Welt:** Raster 8 × 8, Regale mit Wahrscheinlichkeit 0,22 je Zelle, Start links unten, Ziel rechts oben, vier Richtungen; mit Wahrscheinlichkeit *p* rutscht der Roboter quer (*p* ∈ {0; 0,1; 0,2}, Hauptfall 0,1).
* **Belohnung:** „mit Schrittkosten“ (Schritt −1, Ziel +10, netto +9, γ = 0,99; jeder wahre Wert liegt zwischen −100 und +9) oder „ohne Schrittkosten“ (Schritt 0, Ziel +10; Werte zwischen 0 und 10).
* **Protokolle:** vier Arten (Zufallsfahrten; Experte mit 20 % Zufallsrichtung; Mischung aus beiden; Experte mit Fehlern) in sieben Mengen von 500 bis 50 000 Übergängen. Ganze Fahrten, bis die Menge erreicht ist.
* **Lerner (Batch-Q):** Er zählt je (Zelle, Richtung) die Folgezellen und Belohnungen und iteriert die Bellman-Gleichung. Nie gefahrene Paare behalten den Startwert q₀ ∈ {+10, 0, −100}. Bei Gleichstand entscheidet eine feste Zufallsrangfolge je Zelle und Richtung (aus dem Protokoll-Zufalls-Seed); einzelne Zahlen hängen daran.
* **Mindestzahl τ:** Eine Richtung mit weniger als τ Belegen zählt wie −100, also als schlechtestmöglich. Verboten ist sie damit nicht: bei Gleichstand am Rand −100 kann sie gewählt werden. τ = 1 rechnet wie der Startwert −100. Der **harte Ausschluss** lässt in jeder Zelle mit mindestens einem Beleg nur Gefahrenes zur Wahl (in Zellen ganz ohne Beleg wählt auch er eine nie gefahrene Richtung); er ist nur als Vergleich gerechnet.
* **Näherung:** lineare Fitted Q Iteration (Ridge) mit zwei Merkmalssätzen: „Position allein“ (6 Merkmale je Richtung) oder „Position + Zelle“.
* **Maße:** Überschätzung = max_a Q(Start, a) − V_π(Start), in Belohnungseinheiten, V_π exakt. gap = (V* − V_π) / (V* − V_Zufall): 0 beste Fahrt, 1 so schlecht wie Zufall.

## Befunde

Alle Mittel über **60 Labyrinthe** (Zufalls-Seeds 100 bis 159) mit je 28 Protokollsätzen (4 Arten × 7 Mengen; die Sätze eines Labyrinths sind nicht unabhängig, „±“ ist der Standardfehler über die Labyrinthe), insgesamt 1 680 Sätze je Rutschwert. Die Zahlen stehen in `adl_tabelle.json`.

### Nach genügend Iterationen entscheidet der Startwert, wie groß die Überschätzung ist

Voraussetzungen: eine gezählte Tabelle (Batch-Q), das Mittel über viele Datensätze und Protokolle mit Lücken. Der Startwert wirkt nur über nie gefahrene Paare: bei Zufallsfahrten mit 50 000 Übergängen liegen die drei Mittel nah beieinander, beim Experten mit 20 % Zufall und derselben Menge weit auseinander. Für die lineare Näherung (unten) ist der Startwert nicht variiert worden.

Mit Schrittkosten, *p* = 0,1, nach k Iterationen (Mittel ± Standardfehler):

| Startwert | k = 1 | k = 10 | k = 13 | k = 20 | k = 50 | am Fixpunkt |
|---|---|---|---|---|---|---|
| Optimist (+10) | +108,61 | +97,39 | +87,45 | +84,16 | +84,15 | **+84,15 ± 0,77** |
| Nullwert (0) | +98,67 | +68,65 | +49,10 | +46,38 | +46,42 | **+46,42 ± 1,35** |
| Pessimist (−100) | −0,43 | −24,54 | −67,39 | +1,41 | +3,21 | **+3,22 ± 0,23** |

* Im Mittel wächst die Überschätzung **nicht mit jeder Iteration weiter**: sie bleibt beschränkt und sättigt. Ab k = 50 ändern sich die drei Mittel um weniger als 0,5.
* Beim Startwert −100 fällt das Mittel erst (−24,54 bei k = 10, tiefster Stand −67,39 bei k = 13) und steigt dann (+1,41 bei k = 20) auf +3,22. Dieses Tal gibt es auch bei den anderen Rutschwerten; tiefster Stand: −30,00 (*p* = 0), −67,39 (*p* = 0,1), −68,88 (*p* = 0,2), jeweils bei k = 13 (jedes k gerechnet).
* Die Ursache des Tals: Start und Ziel liegen mindestens 14 Schritte auseinander, und jede Iteration trägt die Nachricht vom Ziel höchstens eine Zelle weiter. Bis k = 13 steht der höchste Q-Wert am Start deshalb noch bei −100, während die daraus gelesene Politik im Mittel besser wird; die Überschätzung sinkt also.
* Bis k = 10 steht der höchste Q-Wert am Start in allen 1 680 Sätzen noch bei −100, und die daraus gelesene Politik ist da erst in 1 167 von 1 680 Sätzen besser als −100 (wahrer Wert bei k = 10; im Mittel −75,46).
* **Einzelne Sätze** können sich anders verhalten als das Mittel: von k = 20 nach k = 50 wachsen um mehr als 0,05: 0 Sätze (Startwert +10), 374 (0), 1 409 (−100) von 1 680.
* Ursache (Rechnung): Die Iteration im Zählmodell ist eine Kontraktion und läuft in den Fixpunkt eines Ersatz-MDP, in dem jedes nie gefahrene Paar sofort endet und den Startwert einbringt (Fujimoto, Meger, Precup 2019, Satz 1).

### Ohne Schrittkosten ist „0“ schon pessimistisch

Belohnung ohne Schrittkosten, *p* = 0,1: am Fixpunkt +7,56 (Startwert +10), **+0,30 ± 0,02** (Startwert 0, hier die untere Schranke) und +0,29 (Startwert −100). Mit −100 steigt die Überschätzung **sehr langsam**: −99,19 (k = 1), −8,03 (k = 20), −0,09 (k = 300), +0,29 am Fixpunkt; höchstens 0,05 neben dem Endwert ist das Mittel erst ab k = 504 (jedes k bis 1 200 gerechnet). Deshalb rechnet die App live bis k = 300 und nennt den Fixpunkt getrennt.

Dass „mit Schrittkosten, Startwert −100“ und „ohne Schrittkosten, Startwert 0“ zusammenfallen, ist Rechnung: mit T Schritten bis zum Ziel ist V_A = −100 + 109 · γ^(T−1) und V_B = 10 · γ^(T−1), also V_A + 100 = 10,9 · V_B für jede Politik. Gemessen: gleicher gap in allen 1 680 Sätzen (*p* = 0 und 0,1). Das gilt für Batch-Q mit der jeweiligen unteren Schranke und für die Regel mit τ, nicht für jedes Verfahren.

### Zwei Quellen: der Startwert und, bei Rutschen, die Auswahl des Maximums

* **Ohne Rutschen** (*p* = 0) bleibt beim Startwert −100 nichts übrig: Überschätzung am Fixpunkt **0,00** in allen 1 680 Sätzen; mit +10 und 0 sind es +89,44 und +55,17.
* **Mit Rutschen** (*p* = 0,1) bleiben beim Startwert −100 **+3,22 ± 0,23** (1 456 Sätze über +0,01, in allen 60 Labyrinthen; Median +0,57; größter Wert +83,99).
* **Gegenprobe zur Auswahl** (*p* = 0,1, Startwert −100; 822 Sätze, in denen keine der drei Größen ein nie gefahrenes Paar erreicht; Schätzung am Start minus wahrer Wert): die gelernte Politik im eigenen Zählmodell **+1,65 ± 0,19**, die wirklich beste Politik im selben Modell **−1,50 ± 0,57**, die gelernte Politik im Modell unabhängiger Zweitprotokolle **−4,01 ± 0,69**. Zu hoch wird die Schätzung im Mittel erst, wenn dieselben Daten die Politik auswählen **und** bewerten. Warum ohne Auswahl im Mittel zu niedrig geschätzt wird, ist nicht untersucht. Double Q-Learning, ein bekanntes Gegenmittel, ist **nicht gebaut und nicht gemessen**.

### „Nie Belegtes zählt −100“ (τ = 1) ist fast, aber nicht ganz, ein harter Ausschluss

Gegen einen harten Ausschluss (in jeder Zelle mit mindestens einem Beleg kommt nur Gefahrenes zur Wahl; Zellen ganz ohne Beleg gibt es bei *p* = 0,1 in 1 236 von 1 680 Sätzen, dort wählt auch er eine nie gefahrene Richtung) stimmen die **Q-Werte** der belegten Paare bis auf 1e-10 überein. Die **Politik** weicht nur dort ab, wo ein belegtes Paar genau am Rand −100 gleichauf mit allen unbelegten steht: verschiedener gap in 91 von 1 680 Sätzen (*p* = 0,1; 38 Labyrinthe), in 0 (*p* = 0) und 90 (*p* = 0,2). Die untere Schranke als Wert für Unbelegtes setzt voraus, dass der Lerner die Schranken der Belohnung kennt.

28 Fälle = 4 Datenarten × 7 Mengen, gemessen auf den 60 Messlabyrinthen (*p* = 0,1; „etwa gleich“: Unterschied unter 0,005 oder unter 2 Standardfehlern). Schon das **feste τ = 1** ist gegenüber dem Startwert 0 in **16 von 28** Fällen besser, in keinem schlechter. Ein größeres τ je Fall, **mit dem wahren gap** auf 30 anderen Labyrinthen abgestimmt (also mit Wissen, das im Betrieb fehlt), ist in 17 besser als der Startwert 0, gegenüber τ = 1 nur in 9, in keinem schlechter. Dieselben drei Zahlen (festes τ = 1 gegen 0 / abgestimmtes τ gegen 0 / abgestimmtes τ gegen τ = 1) bei den anderen Rutschwerten: 17 / 17 / 0 (*p* = 0) und 17 / 17 / 9 (*p* = 0,2). Wie das beste τ mit der Datenmenge läuft, lässt sich nicht bestimmen: nur in 3 von 28 Fällen ist es von jedem anderen klar getrennt.

### Mit Näherung kann das Ganze davonlaufen

Lineare Fitted Q Iteration, **nur bis k = 300 gemessen**, davongelaufen heißt max |Q| über 1 000 000:

| Merkmale | *p* = 0 | *p* = 0,1 | *p* = 0,2 |
|---|---|---|---|
| Position + Zelle | 0 von 1 680 | **0 von 1 680** | 0 von 1 680 |
| Position allein (6 je Richtung) | 686 (41 %) | **550 (33 %)** | 389 (23 %) |

* Bei „Position allein“ (*p* = 0,1): 0 % bis k = 20, 4 % bei k = 50, 17 % bei k = 100, 29 % bei k = 200, 33 % bei k = 300. Je Labyrinth ist davon ein Anteil von im Mittel 0,33 ± 0,02 der 28 Sätze betroffen (Spanne 0 bis 0,82).
* **Nicht davongelaufen heißt nicht gut** (*p* = 0,1, k = 300): „Position + Zelle“ hat im Mittel +30,50 ± 1,71 Überschätzung (Median +6,47, gap 0,374); „Position allein“ (1 130 nicht davongelaufene Sätze) im Median +34,50 Überschätzung und gap 0,597.
* Bei „Position allein“ liegen 26 Sätze bei k = 300 mit max |Q| zwischen 100 000 und 1 000 000, also knapp unter der Marke. Das ist eine Messung für diese Merkmale und Protokolle, kein Satz.

### Die Voreinstellungen der App

Welt 908 (*p* = 0,1, 20 000 Übergänge des Experten, Zufalls-Seed 3001) ist **nach ihrem Ergebnis ausgesucht**: Überschätzung am Fixpunkt +107,8 (Startwert +10), +98,0 (0), +0,05 (−100; unterwegs ein Tal bis −93,7 bei k = 13); Startwert 0 führt zu gap 1,05, τ = 1 zu gap 0,00; „Position allein“ läuft bei k = 101 davon, „Position + Zelle“ bleibt bis k = 300 beschränkt (dort gap 0,94, Überschätzung +85,99). Welt 905 ist bei Rutschen 0,1, Protokoll-Zufalls-Seed 3001 und dieser Vorrangregel der kleinste Zufalls-Seed ab 900, bei dem 2 000 Zufallsübergänge mit dem Startwert −100 mindestens +10 Überschätzung ergeben (+17,9; τ = 1: gap 0,20). Mit anderem Protokoll-Zufalls-Seed kann der Rest verschwinden (mit 3002: 0,00). Diese zwei Welten sind Beispiele, keine Messung.

### Mini-Instanz zum Nachrechnen

Gang mit vier Zellen, Start links, Ziel rechts, γ = 0,9, jeder Schritt −1, der Schritt ins Ziel netto +1; 5 von 12 Paaren belegt:

| Startwert | Schätzung am Start | wahrer Wert | Überschätzung | gap |
|---|---|---|---|---|
| +2 | +2 | −10 | +12 | 1,41 |
| 0 | 0 | −10 | +10 | 1,41 |
| −10 (untere Schranke) | −1,09 | −1,09 | 0 | 0 |

Und zum Maximum verrauschter Schätzungen: zwei Richtungen sind wirklich 1/2 wert, je einmal belegt (0 oder 1 gleich wahrscheinlich): das Maximum der beiden Schätzungen ist im Mittel 3/4, also um 1/4 zu hoch.

## Zahl → Test

| Zahl | Test |
|---|---|
| Tabelle der Überschätzung, Tal, Zunahmen einzelner Sätze, ohne Schrittkosten | `tests/test_claims.py::test_ueberschaetzung_mit_schrittkosten`, `test_tal_und_einzelne_saetze`, `test_ohne_schrittkosten` |
| Ohne Rutschen 0,00 / +89,44 / +55,17; Rest +3,22; Kontrolle +1,65 / −1,50 / −4,01 | `test_claims.py::test_zwei_quellen` |
| τ = 1 gegen harten Ausschluss; A mit −100 gleich B mit 0 | `test_claims.py::test_harter_ausschluss`, `test_adl_orakel.py` |
| Festes und abgestimmtes τ | `test_claims.py::test_festes_und_abgestimmtes_tau` |
| Näherung: Anteile, Verlauf über k, nicht davongelaufene Sätze | `test_claims.py::test_naeherung` |
| Voreinstellungen (908, 905) | `test_adl_voreinstellungen.py` |
| Mini-Instanz, zwei Münzen | `test_adl_orakel.py::test_mini_instanz_von_hand`, `test_maximum_verrauschter_schaetzungen_zwei_muenzen` |

## Ehrliche Grenzen

* **Ein Vehikel:** Lagerroboter auf 8 × 8, gezählte Modelle, vier Arten von Protokollen; andere Welten, Belohnungen und Datenlagen sind nicht gemessen.
* **Die Überschätzung ist am Start gemessen**, nicht als mittlerer Fehler über alle Paare.
* **„Sättigt“ ist eine Aussage über das Mittel.** Einzelne Sätze können nach k = 20 noch wachsen (siehe oben).
* Die **untere Schranke** als Startwert setzt voraus, dass der Lerner weiß, wie schlecht es höchstens werden kann.
* **Näherung** nur linear, nur bis k = 300, nur diese Merkmale. Tiefe Netze sind nicht untersucht.
* **Abgestimmtes τ** ist hier mit dem wahren gap gewählt, den man im Betrieb nicht hat; ob eine Schätzung aus den Daten ihn ersetzen kann, misst diese Demo nicht.
* **Plattform:** `np.linalg.solve` kann sich zwischen Windows und Linux in der letzten Stelle unterscheiden; Zahlentests haben Toleranzen, bitgleich sind nur Zufallsströme, Labyrinthe und Protokolle.

## Quellen

* Fujimoto, Meger, Precup (2019), Off-Policy Deep Reinforcement Learning without Exploration (in Teilen gelesen: Satz 1 zum Ersatz-MDP, beschränktes Q-Learning). Satz 1 sagt, dass Q-Learning auf dem Protokoll gegen die optimale Q-Funktion dieses Modells konvergiert; die Iteration hier hat denselben Fixpunkt.
* Hasselt (2010), Double Q-learning (in Teilen gelesen: Kurzfassung, Anfang von Abschnitt 2 und Schluss: das Maximum verrauschter Schätzungen ist als Schätzwert des größten Erwartungswerts nach oben verzerrt).

## Verifikation

Die Suite hat 188 Tests (`pytest --collect-only -q tests`), lokal alle bestanden auf Windows mit Python 3.14. Die CI führt alle Tests, auch die langsamen (`slow`), unter Linux mit Python 3.12 aus.

* **Orakel** (`tests/test_adl_orakel.py`): Batch-Q gegen ein Ersatz-MDP, das aus den Rohübergängen von Hand gebaut und mit eigener Wertiteration gelöst wird; Batch-Q im wahren Modell gegen die exakten Werte; harter Ausschluss gegen Startwert −100; Umrechnung der Belohnungen; die Mini-Instanz in Brüchen.
* **Eigenschaften** (`tests/test_adl_eigenschaften.py`): Monotonie im Startwert, Kontraktion um γ, keine Überschätzung bei unterer Schranke ohne Rutschen, ein Merkmal je Paar ist Batch-Q mit Startwert 0.
* **Zahlen** (`tests/test_claims.py`) aus `adl_tabelle.json`, dazu Neurechnung eines Labyrinths (`tests/test_adl_messreihe.py`).
* **Kern-Kopie** (`tests/test_adl_kern_kopie.py`): Prüfsummen, SplitMix64 gegen Ganzzahlrechnung, Prüfsumme der Protokolle der Voreinstellung.
* **Oberfläche:** AppTest, Urteilstexte, Schnellstarts, Abbildungen, Layout, Footer, Laufzeit-Importe.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `adl_constants.py` | feste Annahmen, Reglergrenzen, Schnellstarts, Farben |
| `rw_logdaten.py`, `rw_rng.py`, `rw_welt.py`, `rw_loeser.py` | Kern: Protokolle, Zählmodell, Batch-Q, Welt, exakte Lösung (SplitMix64) |
| `adl_naeherung.py` | lineare Fitted Q Iteration |
| `adl_evaluation.py` | Live-Rechnung und Urteile |
| `adl_messung.py`, `adl_tabelle.json` | Messreihe und ihre Ergebnisse |
| `adl_texte.py` | Sätze mit Zahlen aus der Messreihe |
| `adl_hand.py` | die Mini-Instanz |
| `adl_visualization.py`, `adl_layout.py`, `adl_presets.py` | Abbildungen, fester Kopf, Permalink und Schnellstarts |
| `tools/adl_messen.py`, `tools/adl_tabelle_neu.py` | Messreihe neu erzeugen |
| `tests/` | Tests (siehe Verifikation) |
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlich |

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Die Messreihe neu erzeugen (ein Prozess; auf dem Entwicklungsrechner zusammen rund 40 Minuten): `python tools/adl_messen.py <teil> <p> <ordner>` für `ueb`, `tau`, `lin` (p = 0, 0.1, 0.2), `kontrolle` (p = 0, 0.1) und `fein` (jedes k; p = 0, 0.1, 0.2), danach `python tools/adl_tabelle_neu.py <ordner>`.

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
