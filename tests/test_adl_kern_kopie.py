"""Die vier Kern-Dateien (`rw_logdaten.py`, `rw_rng.py`, `rw_welt.py`, `rw_loeser.py`) sind unverändert; die Daten sind bitgleich.

Die Prüfsummen sind über den Text mit Unix-Zeilenenden gebildet (unabhängig davon, wie Git die Zeilenenden ablegt)."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

import rw_logdaten as L
import rw_rng as R

ROOT = Path(__file__).resolve().parent.parent
SHA256 = {
    "rw_logdaten.py": "52cf68301d457bb68a42cd713d9864b7327d79e8a9bbf985c730758039212cc5",
    "rw_rng.py": "76eb2bca74ed0acf557f780937f4f2bf8b07178ec9a36f6b27da0f28e8cdd186",
    "rw_welt.py": "420e5d031891e0c5cdf60fe2a36ae0497cc3e79c62c54ea7a700675324b72915",
    "rw_loeser.py": "c457b197468502a6f7df51e4fb7dd60a56e03e680c11ccb1cdc7f5927e20c696",
}


def _sha(pfad):
    return hashlib.sha256(pfad.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


@pytest.mark.parametrize("datei", sorted(SHA256))
def test_pruefsumme_der_kopie(datei):
    assert _sha(ROOT / datei) == SHA256[datei]


def _splitmix_python(seed, i):
    m = (1 << 64) - 1
    z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & m
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
    return z ^ (z >> 31)


def test_splitmix_gegen_ganzzahlrechnung():
    for seed in (0, 908, 3001, 2 ** 63 + 5):
        werte = R.splitmix_u64(seed, np.arange(50))
        assert [int(x) for x in werte] == [_splitmix_python(seed, i) for i in range(50)]


BITGLEICH = {
    "experte": "25633866272a0ed9bba5b8910f4d5dedd96ff24a08c218be69aeb00cb192bfcc",
    "zufall": "07dfe983bf3a0bc9343789396dae6aad4deb5574b6d5a768110ab8bc5d68897d",
}


@pytest.mark.parametrize("art", sorted(BITGLEICH))
def test_daten_der_voreinstellung_bitgleich(art):
    """Die ersten 100 Übergänge in Welt 908 (Rutschen 0,1, Zufalls-Seed 3001)."""
    inst = L.Inst(8, 908, 0.1)
    D = L.daten(inst, art, 500, 3001)
    assert L.pruefsumme(D, 100) == BITGLEICH[art]


def test_erste_uebergaenge_der_voreinstellung():
    s, a, r, s2 = L.flach(L.daten(L.Inst(8, 908, 0.1), "experte", 500, 3001))
    assert [(int(s[i]), int(a[i]), float(r[i]), int(s2[i])) for i in range(3)] == [(42, 0, -1.0, 35), (35, 0, -1.0, 29), (29, 0, -1.0, 29)]
