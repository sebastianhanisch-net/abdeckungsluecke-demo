"""Setzt adl_tabelle.json aus den Teildateien von tools/adl_messen.py zusammen.

Aufruf:  python tools/adl_tabelle_neu.py <ordner mit den Teildateien>
Erwartet: ueb, tau, lin, fein für p = 0, 0.1, 0.2; kontrolle für p = 0, 0.1."""

import json
import sys
from pathlib import Path

WURZEL = Path(__file__).resolve().parent.parent
TEILE = {"ueb": ("0", "0.1", "0.2"), "tau": ("0", "0.1", "0.2"), "lin": ("0", "0.1", "0.2"), "kontrolle": ("0", "0.1"), "fein": ("0", "0.1", "0.2")}

KOPF = dict(
    beschreibung="Vorgerechnete Messreihe der Demo: 60 Labyrinthe (Seeds 100 bis 159), Lagerroboter 8 x 8, je Labyrinth 28 Datensätze (4 Datenarten x 7 Mengen).",
    erzeugt_mit=["tools/adl_messen.py <teil> <p> <ordner>", "tools/adl_tabelle_neu.py <ordner>"],
)


def baue(ordner):
    ordner = Path(ordner)
    tabelle = dict(KOPF, p={})
    for teil, ps in TEILE.items():
        for p in ps:
            daten = json.loads((ordner / f"{teil}_{p}.json").read_text(encoding="utf-8"))
            tabelle["p"].setdefault(p, {})[teil] = daten
    return tabelle


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    ziel = WURZEL / "adl_tabelle.json"
    ziel.write_text(json.dumps(baue(sys.argv[1]), ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"geschrieben: {ziel.name}, {ziel.stat().st_size} Bytes")
