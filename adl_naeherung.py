"""Lineare Fitted Q Iteration im Zählmodell (Ridge-Regression), für den Reiter „Und mit Näherung?“.

Je Iteration: w = argmin Summe über die Belege (phi(s, a) w − (r + gamma · max_a' phi(s', a') w_alt))² + lam |w|², Gewicht je Paar = Zahl der Belege
(gleichwertig zur Summe über die Übergänge); Start w = 0. Unbelegte Paare haben Gewicht 0, ihr Wert kommt allein aus den Merkmalen. Divergenz:
max |Q| > 1e6 (oder nicht endlich). Merkmale 'pos': je Richtung [1, Zeile, Spalte, Zeile·Spalte, Zeile², Spalte²]; 'onehot+pos': eigenes Merkmal je
(Zelle, Richtung) plus je Richtung [1, Zeile, Spalte]. Zeile und Spalte auf [0, 1] skaliert."""

import numpy as np

SCHRANKE = 1e6


def merkmale(inst, art):
    """Merkmalsmatrix Phi (4 S, d); Zeile 4 s + a."""
    w = inst.welt
    S = inst.S
    zc = np.array(w.zellen, dtype=float) / (w.zeilen - 1)
    r, c = zc[:, 0], zc[:, 1]
    if art == "onehot+pos":
        pos = np.stack([np.ones(S), r, c], axis=1)
        d_one = 4 * S
    elif art == "pos":
        pos = np.stack([np.ones(S), r, c, r * c, r * r, c * c], axis=1)
        d_one = 0
    else:
        raise ValueError(art)
    nf = pos.shape[1]
    Phi = np.zeros((S * 4, d_one + 4 * nf))
    for s in range(S):
        for a in range(4):
            row = 4 * s + a
            if d_one:
                Phi[row, row] = 1.0
            Phi[row, d_one + a * nf: d_one + (a + 1) * nf] = pos[s]
    return Phi


def lineare_fqi(inst, M, Phi, lam, K, snaps=(), schranke=SCHRANKE):
    """K Iterationen. Rückgabe dict: Q (letzte Iterierte), snaps {k: Q}, maxq (Liste max |Q| je k = 1, 2, ...), divergiert (bool), k_div (int oder None)."""
    S = inst.S
    gew = M["n"].reshape(-1)
    Pn = M["P"].reshape(S * 4, S)
    Rbar = M["R"].reshape(-1)
    d = Phi.shape[1]
    A = np.linalg.solve(Phi.T @ (gew[:, None] * Phi) + lam * np.eye(d), Phi.T * gew[None, :])
    end = inst.welt.endzustand
    Q = (Phi @ np.zeros(d)).reshape(S, 4)
    out, maxq, k_div = {}, [], None
    snaps = set(snaps)
    for k in range(1, K + 1):
        V = Q.max(axis=1)
        V[end] = 0.0
        w = A @ (Rbar + inst.gamma * (Pn @ V))
        Q = (Phi @ w).reshape(S, 4)
        groesste = float(np.abs(Q).max()) if np.all(np.isfinite(Q)) else float("inf")
        maxq.append(groesste)
        if not groesste <= schranke:
            k_div = k
            break
        if k in snaps:
            out[k] = Q.copy()
    return dict(Q=Q, snaps=out, maxq=maxq, divergiert=k_div is not None, k_div=k_div)
