"""Gemeinsame Pfade, BLAS auf einem Thread (vor dem ersten numpy-Import) und die Instanzen, an denen die Rechnungen geprüft werden."""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import adl_evaluation as E  # noqa: E402
import adl_messung as Me  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: längere Läufe (App, Reproduktion der Messreihe)")


@pytest.fixture(scope="session")
def welt_908():
    """Die Voreinstellung der App: Welt 908, Rutschen 0,1, Experte, 20 000 Übergänge, Zufalls-Seed 3001."""
    return E.live_welt(908, 0.1, "experte", 20000, 3001)


@pytest.fixture(scope="session")
def tabelle():
    return Me.lade_tabelle()
