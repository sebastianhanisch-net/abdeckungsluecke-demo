"""Plotly-Abbildungen; alle Achsen fest (kein Zoomen auf Touch-Geräten)."""

import numpy as np
import plotly.graph_objects as go

import adl_constants as C
from rw_welt import AKTION_PFEILE

KONV_X = 450                 # Lage des Punktes „konvergiert“ auf der logarithmischen k-Achse
_TICKS = [1, 2, 5, 10, 20, 50, 100, 200, 300, KONV_X]
_TICKTEXT = ["1", "2", "5", "10", "20", "50", "100", "200", "300", "konv."]


def _fest(fig, hoehe=360):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=30, b=10), dragmode=False)
    return fig


def build_ueberschaetzung(ueb, konv, q0, mittel_k, mittel):
    """ueb: Werte dieser Welt für k = 1..len; mittel_k: k = 1..K_MAX und 'konv', mittel: Mittel über die 60 Labyrinthe."""
    farbe = C.FARBE_Q0[q0]
    ks = np.arange(1, len(ueb) + 1)
    mk = [KONV_X if k == "konv" else k for k in mittel_k]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=mk, y=mittel, mode="lines", name="Mittel über 60 Labyrinthe (vorgerechnet)",
                             line=dict(color=C.FARBE_MITTEL, dash="dash", width=2)))
    fig.add_trace(go.Scatter(x=ks, y=ueb, mode="lines", name="diese Welt (live)", line=dict(color=farbe, width=3)))
    fig.add_trace(go.Scatter(x=[KONV_X], y=[konv], mode="markers", name="diese Welt, konvergiert", marker=dict(color=farbe, size=11, symbol="diamond")))
    fig.add_hline(y=0, line=dict(color="rgba(128,128,128,0.6)", width=1))
    werte = np.concatenate([np.asarray(ueb, dtype=float), np.asarray(mittel, dtype=float), [konv, 0.0]])
    spanne = max(werte.max() - werte.min(), 10.0)
    fig.update_yaxes(title="Überschätzung (Belohnungseinheiten)", range=[werte.min() - 0.08 * spanne, werte.max() + 0.08 * spanne])
    fig.update_xaxes(title="Iterationen k", type="log", tickvals=_TICKS, ticktext=_TICKTEXT, range=[-0.05, np.log10(KONV_X) + 0.08])
    fig.update_layout(legend=dict(orientation="h", y=1.14, x=0))
    return _fest(fig, 380)


def build_raster(inst, pi, n, tau=1):
    """Die Welt mit der Politik: je Zelle vier Dreiecke (Richtungen), rot = Paar mit weniger als τ Belegen; Pfeil = gewählte Richtung."""
    w = inst.welt
    Z, S = w.zeilen, w.spalten
    fig = go.Figure()
    shapes, annos = [], []
    index = {zelle: s for s, zelle in enumerate(w.zellen)}
    for r in range(Z):
        for c in range(S):
            x0, x1, y0, y1 = c, c + 1, Z - r - 1, Z - r
            s = index.get((r, c))
            if s is None:
                shapes.append(dict(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor=C.FARBE_WAND if w.wand[r, c] else "rgba(128,128,128,0.25)", line=dict(width=1, color="white")))
                continue
            if s == w.ziel:
                shapes.append(dict(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor="rgba(44,160,44,0.45)", line=dict(width=1, color="gray")))
                annos.append(dict(x=x0 + 0.5, y=y0 + 0.5, text="<b>Ziel</b>", showarrow=False, font=dict(size=12)))
                continue
            mx, my = x0 + 0.5, y0 + 0.5
            ecken = {0: ((x0, y1), (x1, y1)), 1: ((x1, y1), (x1, y0)), 2: ((x1, y0), (x0, y0)), 3: ((x0, y0), (x0, y1))}
            for a, ((ax, ay), (bx, by)) in ecken.items():
                farbe = C.FARBE_UNBELEGT if n[s, a] < max(tau, 1) else C.FARBE_BELEGT
                shapes.append(dict(type="path", path=f"M {mx},{my} L {ax},{ay} L {bx},{by} Z", fillcolor=farbe, line=dict(width=0.5, color="white")))
            gewaehlt_unbelegt = n[s, pi[s]] < max(tau, 1)
            if gewaehlt_unbelegt:
                shapes.append(dict(type="rect", x0=x0 + 0.04, x1=x1 - 0.04, y0=y0 + 0.04, y1=y1 - 0.04, line=dict(width=3, color="#7f0000")))
            annos.append(dict(x=mx, y=my, text=f"<b>{AKTION_PFEILE[pi[s]]}</b>", showarrow=False, font=dict(size=18, color="black"),
                              bgcolor="rgba(255,255,255,0.75)"))
            if s == w.start:
                annos.append(dict(x=x0 + 0.15, y=y0 + 0.15, text="S", showarrow=False, font=dict(size=11, color="black")))
    fig.add_trace(go.Scatter(x=[0, S], y=[0, Z], mode="markers", marker=dict(opacity=0), hoverinfo="skip", showlegend=False))
    fig.update_layout(shapes=shapes, annotations=annos, showlegend=False)
    fig.update_xaxes(visible=False, range=[-0.05, S + 0.05])
    fig.update_yaxes(visible=False, range=[-0.05, Z + 0.05], scaleanchor=None)
    return _fest(fig, 380)


def build_rutschen(ps, werte):
    """Balken: mittlere Überschätzung mit Startwert −100 je Rutschwahrscheinlichkeit."""
    fig = go.Figure(go.Bar(x=[f"Rutschen {str(p).replace('.', ',')}" for p in ps], y=werte, marker_color=C.FARBE_Q0[-100.0],
                           text=[f"{v:.2f}".replace(".", ",") for v in werte], textposition="outside"))
    fig.update_yaxes(title="Überschätzung (Mittel)", range=[0, max(werte) * 1.35 + 0.1])
    return _fest(fig, 250)


def build_tau(taus, live, mittel, gap_bq0, tau_wahl):
    x = [str(t) for t in taus]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=mittel, mode="lines+markers", name="Mittel über 60 Labyrinthe (vorgerechnet)", line=dict(color=C.FARBE_MITTEL, dash="dash", width=2)))
    fig.add_trace(go.Scatter(x=x, y=live, mode="lines+markers", name="diese Welt (live)", line=dict(color=C.FARBE_TAU, width=3), marker=dict(size=9)))
    fig.add_trace(go.Scatter(x=[str(tau_wahl)], y=[live[list(taus).index(tau_wahl)]], mode="markers", name=f"gewählt: τ = {tau_wahl}",
                             marker=dict(size=17, symbol="circle-open", color="black", line=dict(width=2))))
    fig.add_hline(y=gap_bq0, line=dict(color=C.FARBE_Q0[0.0], width=2, dash="dot"), annotation_text="Startwert 0, ohne Beschränkung", annotation_position="top right")
    hoch = max(1.3, max(max(live), max(mittel), gap_bq0) * 1.1)
    fig.update_yaxes(title="gap (0 = optimal, 1 = wie Zufall)", range=[-0.05, hoch])
    fig.update_xaxes(title="τ (Mindestzahl Belege je Paar); τ = 1 rechnet wie der Startwert −100", type="category")
    fig.update_layout(legend=dict(orientation="h", y=1.16, x=0))
    return _fest(fig, 380)


def build_maxq(maxq, k_wahl, merkmale):
    ks = np.arange(1, len(maxq) + 1)
    y = [max(min(v, 1e12), 1e-3) for v in maxq]
    fig = go.Figure(go.Scatter(x=ks, y=y, mode="lines", line=dict(color=C.FARBE_MERKMAL[merkmale], width=3), name="max |Q|", showlegend=False))
    fig.add_hline(y=C.SCHRANKE, line=dict(color="black", dash="dash"), annotation_text="Divergenzmarke 1 000 000", annotation_position="bottom right")
    fig.add_vline(x=k_wahl, line=dict(color="rgba(128,128,128,0.8)", dash="dot"))
    hoch = max(np.log10(max(y)), np.log10(C.SCHRANKE)) + 0.4
    fig.update_yaxes(title="größtes |Q| (logarithmisch)", type="log", range=[min(0.0, np.log10(min(y))) - 0.1, hoch])
    fig.update_xaxes(title="Iterationen k", range=[0, C.K_MAX])
    return _fest(fig, 340)


def build_anteil(anteile, p):
    """anteile: {merkmale: Liste der Anteile divergierter Datensätze bis k = 1..K}."""
    fig = go.Figure()
    for m, werte in anteile.items():
        fig.add_trace(go.Scatter(x=np.arange(1, len(werte) + 1), y=[100 * v for v in werte], mode="lines", name=C.MERKMAL_NAMEN[m].split(" (")[0],
                                 line=dict(color=C.FARBE_MERKMAL[m], width=3)))
    fig.update_yaxes(title="Anteil divergierter Datensätze (%)", range=[-2, 55])
    fig.update_xaxes(title="Iterationen k", range=[0, C.K_MAX])
    fig.update_layout(legend=dict(orientation="h", y=1.14, x=0))
    return _fest(fig, 340)
