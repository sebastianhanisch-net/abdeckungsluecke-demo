"""Erzeugt die Teile der Messreihe neu (ein Prozess, ein BLAS-Thread).

Aufruf:  python tools/adl_messen.py <teil> <p> <ausgabeordner>
    teil: ueb (Überschätzung über k und Vergleich mit dem harten Ausschluss), lin (lineare Näherung), kontrolle (Auswahl-Kontrolle), tau (Beschränkung),
          fein (Überschätzung für jedes k; ohne Schrittkosten mit Startwert −100 bis k = 1200; Zellen ohne Beleg)
    p:    0, 0.1 oder 0.2 (Rutschen)
Danach:  python tools/adl_tabelle_neu.py <ausgabeordner>   (schreibt adl_tabelle.json)"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import adl_constants as C  # noqa: E402
import adl_messung as Me  # noqa: E402


def lauf(teil, p, ordner):
    t0 = time.time()
    labs = {}
    if teil == "tau":
        abstimm = {}
        for i, lab in enumerate(C.ABSTIMM):
            abstimm[lab] = Me.lab_tau(lab, p, abstimm=True)
            if i % 10 == 9:
                print(f"tau abstimm {i + 1} Labyrinthe, {time.time() - t0:.0f} s", flush=True)
    funktion = {"ueb": Me.lab_ueb, "lin": Me.lab_lin, "kontrolle": Me.lab_kontrolle, "tau": Me.lab_tau, "fein": Me.lab_fein}[teil]
    for i, lab in enumerate(C.MESS):
        labs[lab] = funktion(lab, p)
        if i % 10 == 9:
            print(f"{teil} p={p} {i + 1} Labyrinthe, {time.time() - t0:.0f} s", flush=True)
    if teil == "tau":
        ergebnis = Me.aggregiere_tau(abstimm, labs)
    else:
        ergebnis = {"ueb": Me.aggregiere_ueb, "lin": Me.aggregiere_lin, "kontrolle": Me.aggregiere_kontrolle, "fein": Me.aggregiere_fein}[teil](labs)
    Path(ordner).mkdir(parents=True, exist_ok=True)
    ziel = Path(ordner) / f"{teil}_{p:g}.json"
    ziel.write_text(json.dumps(ergebnis), encoding="utf-8")
    print(f"fertig: {ziel} nach {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    lauf(sys.argv[1], float(sys.argv[2]), sys.argv[3])
