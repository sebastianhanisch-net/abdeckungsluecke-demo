"""Die Lücke in den Logdaten: was nimmt ein Lerner über Wege an, die nie gefahren wurden? Überschätzung je Startwert, Mindestzahl Belege, Näherung.

Start: streamlit run app.py"""

import streamlit as st

import adl_constants as C
import adl_evaluation as E
import adl_hand as H
import adl_messung as Me
import adl_presets as P
import adl_texte as T
import adl_visualization as V
from adl_layout import dunkles_design, kopf_css

GITHUB = "https://github.com/sebastianhanisch-net/"
EIGENES_REPO = GITHUB + "abdeckungsluecke-demo"
GESCHWISTER = (("Aus Logdaten lernen", "logdaten-lernen-demo"), ("Misstrauen gegen Lücken", "pessimismus-offline-demo"),
               ("Eine Politik prüfen, ohne sie zu fahren", "politik-ohne-test-demo"), ("Kopieren oder die Belohnung lesen?", "datenqualitaet-offline-demo"))

st.set_page_config(page_title="Die Lücke in den Logdaten – Sebastian Hanisch", layout="wide")
st.html(kopf_css(dunkles_design()))


@st.cache_data
def tabelle():
    return Me.lade_tabelle()


@st.cache_resource(max_entries=32, show_spinner="Daten erzeugen und zählen ...")
def welt_bauen(welt_seed, p, art, n, dseed):
    return E.live_welt(welt_seed, p, art, n, dseed)


@st.cache_data(max_entries=128)
def verlauf(welt_seed, p, art, n, dseed, bel, q0):
    return E.verlauf(welt_bauen(welt_seed, p, art, n, dseed), bel, q0)


@st.cache_data(max_entries=64)
def tau_reihe(welt_seed, p, art, n, dseed):
    welt = welt_bauen(welt_seed, p, art, n, dseed)
    reihe = [E.gap_tau(welt, t) for t in C.TAUS]
    return [g for g, _ in reihe], [pi.tolist() for _, pi in reihe], E.gap_batch_q0(welt)


with st.container(key="kopf"):
    st.title("🕳️ Die Lücke in den Logdaten: was der Startwert daraus macht")
st.markdown(
    "Ein Lagerroboter lernt allein aus alten Fahrtprotokollen, wie er zum Ziel kommt. Viele Richtungen wurden in manchen Zellen **nie gefahren**. "
    "**Was nimmt er über diese Wege an?** Die Antwort ist ein einziger Zahlenwert, der Startwert, und er bestimmt mit, wie sehr sich die gelernte Politik "
    "überschätzt."
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/was-im-protokoll-fehlt-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Lagerroboter soll den Weg zum Ziel lernen, darf aber nicht selbst fahren. Er hat nur das Fahrtenbuch früherer Fahrten. Viele Richtungen wurden in manchen Feldern nie gefahren, und trotzdem muss seine Rechnung für sie eine Zahl annehmen.

Setzt er dafür etwas Günstiges an, zieht es ihn ins Unbekannte, und er verspricht sich mehr, als er bekommt. Setzt er das Schlechteste an, was möglich ist, bleibt meist nur ein kleiner Rest: Wenn der Roboter rutschen kann, wählt er auch aus den bekannten Richtungen gern die, die im Buch zufällig gut aussehen.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/was-im-protokoll-fehlt-erklaert.html)
        """
    )
# erklaerseite:einfach:end
st.caption(
    "Teil der Reihe „Offline-Reinforcement-Learning“: "
    + " · ".join(f"[{titel}]({GITHUB}{repo})" for titel, repo in GESCHWISTER)
    + f". Code dieser Demo: [abdeckungsluecke-demo]({EIGENES_REPO}). "
    "Die Adresszeile spiegelt die Einstellungen; Link kopieren, um diese Ansicht zu teilen."
)

P.load_permalink_settings()
P.init_session_state_defaults()

with st.sidebar:
    P.sidebar_presets()
    st.header("⚙️ Einstellungen")
    spalte_a, spalte_b = st.columns([3, 1])
    with spalte_a:
        welt_seed = st.number_input("Welt (Zufalls-Seed)", min_value=P.bounds("welt_input")[0], max_value=P.bounds("welt_input")[1], step=1, key="welt_input",
                                    help="Bestimmt die Regale; Start (links unten) und Ziel (rechts oben) sind immer gleich. Welt 908 ist ein ausgesuchtes Beispiel, keine Messung.")
    with spalte_b:
        st.write("")
        st.button("🎲", on_click=P.randomize_welt, help="Zufällige Welt", key="wuerfeln")
    art = st.selectbox("Wer hat die Fahrten gemacht?", list(C.ARTEN), format_func=C.ART_NAMEN.get, key="art_select",
                       help="Zufallsfahrten: jede Richtung gleich oft. Experte: die beste Richtung, in 20 % der Fälle eine zufällige. Mischung: je Fahrt per Münzwurf Experte oder Zufall. "
                            "Experte mit Fehlern: in etwa einem Viertel der Zellen eine feste, zufällig gezogene Richtung (oft falsch), sonst wie der Experte.")
    n = st.select_slider("Übergänge in den Protokollen", options=list(C.NS), format_func=E.tausend, key="n_select",
                         help="Ganze Fahrten werden aufgezeichnet, bis mindestens so viele Übergänge zusammen sind.")
    p = st.select_slider("Rutschen (Wahrscheinlichkeit)", options=list(C.P_WERTE), format_func=T.p_text, key="p_select",
                         help="Mit dieser Wahrscheinlichkeit rutscht der Roboter quer zur gewählten Richtung.")
    dseed = st.number_input("Protokolle (Zufalls-Seed)", min_value=P.bounds("dseed_input")[0], max_value=P.bounds("dseed_input")[1], step=1, key="dseed_input",
                            help="Andere Fahrten in derselben Welt (beim Experten mit Fehlern auch andere Fehler); dieselbe Zahl bestimmt den Vorrang bei Gleichstand.")

schluessel = (int(welt_seed), float(p), art, int(n), int(dseed))
welt = welt_bauen(*schluessel)
tab = tabelle()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Übergänge im Protokoll", E.tausend(welt.n_uebergaenge))
m2.metric("Paare (Zelle, Richtung) belegt", f"{round(100 * welt.abdeckung)} %")
m3.metric("Zellen der Welt", welt.zustaende)
m4.metric("Beste mögliche Fahrt ab Start", E.zahl(welt.inst["A"].vstar), help="Wert der besten Politik (mit Schrittkosten), dem Lerner unbekannt.")

reiter_1, reiter_2, reiter_3 = st.tabs(["1 · Annahme über Unbekanntes", "2 · Zu selten Gefahrenes zählt −100", "3 · Und mit Näherung?"])

with reiter_1:
    spalte_a, spalte_b = st.columns([3, 2])
    with spalte_b:
        bel = st.radio("Belohnung", list(C.BEL_NAMEN), format_func=lambda b: f"{C.BEL_NAMEN[b]} ({C.BEL_LANG[b]})", key="bel_radio", horizontal=False)
    with spalte_a:
        q0 = st.radio("Startwert für nie Gefahrenes", list(C.Q0_WERTE), format_func=lambda q: C.Q0_NAMEN[bel][q], key="q0_radio", horizontal=True)
    lauf = verlauf(*schluessel, bel, q0)
    art_u, text_u = E.verdict_ueberschaetzung(lauf["konv"])
    getattr(st, art_u)(text_u)
    art_s, text_s = E.verdict_saettigung(lauf["ueb"], lauf["konv"])
    getattr(st, art_s)(text_s)

    links, rechts = st.columns([3, 2])
    with links:
        mittel_k, mittel = T.mittel_kurve(tab, p, bel, q0)
        st.plotly_chart(V.build_ueberschaetzung(lauf["ueb"], lauf["konv"], q0, mittel_k, mittel), width="stretch", key="chart_ueb")
        st.caption(T.hinweis_mittel(tab, p, bel, q0))
    with rechts:
        st.markdown("**Die gelernte Politik**")
        st.plotly_chart(V.build_raster(welt.inst[bel], lauf["pi"], lauf["n"]), width="stretch", key="chart_raster")
        st.caption("Jede Zelle ist in vier Richtungen geteilt; rot = nie gefahren. Der Pfeil ist die gewählte Richtung; dunkelrot umrandet: sie wurde nie gefahren. "
                   f"Wahrer Wert dieser Politik ab Start {E.zahl(lauf['wert'])}, gap {E.zahl(lauf['gap'])} (0 = beste Fahrt, 1 = so schlecht wie Zufall).")

    if bel == "A":
        st.markdown("**Bleibt mit dem Startwert −100 etwas übrig?**")
        spalte_a, spalte_b = st.columns([2, 3])
        with spalte_a:
            st.plotly_chart(V.build_rutschen(C.P_WERTE, T.rutschen_werte(tab)), width="stretch", key="chart_rutschen")
        with spalte_b:
            st.write(T.satz_rutschen(tab))

with reiter_2:
    st.caption("Diese Ansicht rechnet immer mit Schrittkosten. Eine Richtung mit weniger als τ Belegen zählt wie −100, also als schlechtestmöglich. Verboten ist "
               "sie damit nicht: steht auch jede ausreichend belegte Richtung der Zelle bei −100, kann trotzdem eine solche gewählt werden. τ = 1 rechnet wie der "
               "Startwert −100 (der Lerner muss dafür die Schranken der Belohnung kennen).")
    tau = st.select_slider("Mindestzahl Belege je Paar (τ): seltener Gefahrenes zählt −100", options=list(C.TAUS), key="tau_select")
    gaps, politiken, gap_bq0 = tau_reihe(*schluessel)
    j = list(C.TAUS).index(tau)
    art_t, text_t = E.verdict_tau(tau, gaps[j], gap_bq0)
    getattr(st, art_t)(text_t)
    if tau == 1:
        art_g, text_g = E.verdict_gleich(E.hart(welt))
        getattr(st, art_g)(text_g)
        st.caption(T.satz_hart(tab, p))

    links, rechts = st.columns([3, 2])
    with links:
        zelle = next(z for z in tab["p"][T.pk(p)]["tau"]["zellen"] if z["art"] == art and z["N"] == n)
        st.plotly_chart(V.build_tau(C.TAUS, gaps, zelle["gap_tau"], gap_bq0, tau), width="stretch", key="chart_tau")
        st.caption(T.satz_tau_mittel(tab, p, art, n, tau))
    with rechts:
        st.markdown(f"**Politik mit τ = {tau}**")
        st.plotly_chart(V.build_raster(welt.inst["A"], politiken[j], welt.M["A"]["n"], tau), width="stretch", key="chart_raster_tau")
        st.caption(f"Rot = weniger als τ = {tau} Belege: zählt −100. Dunkelrot umrandet: trotzdem gewählt (alle Richtungen der Zelle stehen bei −100).")

with reiter_3:
    st.caption("Statt je Paar einen eigenen Wert zu führen, schätzt der Lerner die Werte hier aus wenigen Merkmalen (lineare Fitted Q Iteration, Startwerte 0, "
               "mit Schrittkosten).")
    spalte_a, spalte_b = st.columns([2, 3])
    with spalte_a:
        merkmale = st.radio("Merkmale", list(C.MERKMALE), format_func=C.MERKMAL_NAMEN.get, key="merkmal_radio")
    with spalte_b:
        k = st.slider("Iterationen k", min_value=P.bounds("k_slider")[0], max_value=P.bounds("k_slider")[1], key="k_slider")
    naeh = E.naeherung(welt, merkmale, k)
    art_d, text_d = E.verdict_divergenz(naeh, merkmale)
    getattr(st, art_d)(text_d)
    links, rechts = st.columns(2)
    with links:
        st.markdown("**Diese Welt: größtes |Q| je Iteration**")
        st.plotly_chart(V.build_maxq(naeh["maxq"], k, merkmale), width="stretch", key="chart_maxq")
    with rechts:
        st.markdown(f"**{T.LABYRINTHE} Labyrinthe: Anteil davongelaufener Datensätze (vorgerechnet)**")
        lin = tab["p"][T.pk(p)]["lin"]
        st.plotly_chart(V.build_anteil({m: lin[f"{m}|0.001"]["bis_k"] for m in C.MERKMALE}, p), width="stretch", key="chart_anteil")
    st.caption(T.satz_anteil(tab, p) + f" Gemessen nur bis k = {C.K_MAX} und nur für diese Merkmale.")

with st.expander("So funktioniert das", expanded=True):
    st.markdown(
        "Der Lerner zählt in den Protokollen, was auf jede Richtung in jeder Zelle folgte, und rechnet daraus aus, wie gut jede Richtung ist "
        "(**Batch-Q-Learning**). Für Richtungen, die nie gefahren wurden, gibt es nichts zu zählen. Er muss etwas annehmen:\n\n"
        "* **Optimist:** „Das Unbekannte ist mindestens so gut wie das Ziel.“\n"
        "* **Nullwert:** „Das Unbekannte ist 0 wert.“ Mit Schrittkosten ist das immer noch sehr gut, weil jeder echte Schritt kostet.\n"
        "* **Pessimist:** „Das Unbekannte ist so schlecht, wie es überhaupt sein kann.“\n\n"
        "Die Überschätzung ist der Abstand zwischen dem, was die eigene Rechnung der gelernten Politik am Start verspricht, und dem, was sie wirklich bringt.\n\n"
        "**Die Kernaussage:** Nach genügend Iterationen entscheidet der Startwert, wie groß die Überschätzung ist (Mittel über 60 Labyrinthe; mit Rutschen "
        "bleibt auch beim Pessimisten ein kleiner Rest). Das gilt für die gezählte Tabelle und für Protokolle mit Lücken: bei Zufallsfahrten mit 50 000 Übergängen "
        "liegen die drei Mittel nah beieinander. Unterwegs kann die Kurve weit darunter oder darüber liegen: wer früh abbricht, sieht ein anderes Bild."
    )

with st.expander("Fachteil: Ersatz-MDP, Gleichstände, Belohnungen, Maximum, abgestimmtes τ, Literatur"):
    kontrolle = tab["p"]["0.1"]["kontrolle"]["alle_drei"]
    vergleich = tab["p"][T.pk(p)]["tau"]["vergleich"]
    eindeutig = tab["p"][T.pk(p)]["tau"]["eindeutig"]
    st.markdown(
        "**Ersatz-MDP.** Batch-Q mit Startwert q₀ rechnet genau das MDP aus, in dem jedes nie gefahrene Paar sofort endet und q₀ einbringt; die belegten Paare "
        "haben die gezählten Übergänge und Belohnungen (Fujimoto, Meger, Precup 2019, Satz 1: Q-Learning auf dem Protokoll konvergiert gegen die optimale "
        "Q-Funktion dieses Modells; die Iteration hier hat denselben Fixpunkt). "
        "Deshalb laufen die Werte im Tabellenfall nicht davon: die Rechnung ist eine Kontraktion (γ < 1) und endet in einem Fixpunkt.\n\n"
        "**Gleichstände am Rand.** Ein belegtes Paar kann genau bei −100 liegen (Folgezelle ohne eine belegte Richtung). Dann steht es gleichauf mit allen nie "
        "gefahrenen Paaren, und die feste Zufallsrangfolge (aus dem Protokoll-Zufalls-Seed) kann eines davon wählen; einzelne Zahlen hängen an dieser Rangfolge. "
        "Der harte Ausschluss lässt in jeder Zelle mit mindestens einem Beleg nur Gefahrenes zur Wahl; in Zellen ganz ohne Beleg wählt auch er eine nie gefahrene "
        "Richtung.\n\n"
        "**Zwei Belohnungen.** Mit T Schritten bis zum Ziel ist V_A = −100 + 109 · γ^(T−1) und V_B = 10 · γ^(T−1), also V_A + 100 = 10,9 · V_B für jede Politik. "
        "Deshalb liefern „mit Schrittkosten, Startwert −100“ und „ohne Schrittkosten, Startwert 0“ dieselbe Politik und denselben gap. Das gilt für Batch-Q mit "
        "der jeweiligen unteren Schranke und für die Regel mit τ (seltener Belegtes zählt als untere Schranke), nicht für jedes Verfahren.\n\n"
        "**Maximum verrauschter Schätzungen.** Zwei Richtungen sind wirklich 1/2 wert und je einmal belegt (Wert 0 oder 1 mit gleicher Wahrscheinlichkeit): das "
        "Maximum der beiden Schätzungen ist im Mittel 3/4, also 1/4 zu hoch. Gegenprobe in den Labyrinthen (Rutschen 0,1, Startwert −100, "
        f"{E.tausend(kontrolle['gierig']['datensaetze'])} Datensätze, in denen keine der drei Größen ein nie gefahrenes Paar erreicht; Schätzung am Start minus "
        f"wahrer Wert, Mittel ± Standardfehler): die gelernte Politik im eigenen Modell {E.mit_vorzeichen(kontrolle['gierig']['mittel'])} ± "
        f"{E.zahl(kontrolle['gierig']['se'])}, die wirklich beste Politik im selben Modell {E.mit_vorzeichen(kontrolle['fest']['mittel'])} ± "
        f"{E.zahl(kontrolle['fest']['se'])}, die gelernte Politik im Modell unabhängiger Zweitprotokolle {E.mit_vorzeichen(kontrolle['zweit']['mittel'])} ± "
        f"{E.zahl(kontrolle['zweit']['se'])}. Zu hoch wird die Schätzung im Mittel erst, wenn dieselben Daten die Politik auswählen und bewerten. Warum ohne "
        "Auswahl im Mittel zu niedrig geschätzt wird, ist hier nicht untersucht. **Double Q-Learning, ein bekanntes Gegenmittel, ist nicht gebaut und nicht "
        "gemessen.**\n\n"
        "**Näherung.** Lineare Fitted Q Iteration mit Ridge-Regression (λ = 0,001), Gewicht je Paar = Zahl der Belege. Davongelaufen heißt: max |Q| über "
        "1 000 000. Das ist eine Messung für diese Merkmale und Daten, kein Satz.\n\n"
        f"**Festes und abgestimmtes τ.** 28 Fälle = 4 Datenarten × 7 Mengen, gemessen auf den {T.LABYRINTHE} Messlabyrinthen (Rutschen {T.p_text(p)}; die Fälle "
        "sind nicht unabhängig; „etwa gleich“: Unterschied unter 0,005 oder unter 2 Standardfehlern). Schon das **feste τ = 1** ist gegenüber dem Startwert 0 in "
        f"{vergleich['fest1_bq0'][0]} von 28 Fällen besser und in {vergleich['fest1_bq0'][2]} schlechter. Ein τ je Fall, **mit dem wahren gap** auf 30 anderen "
        f"Labyrinthen abgestimmt (mit Orakel), ist in {vergleich['bq0'][0]} Fällen besser als der Startwert 0 (schlechter in {vergleich['bq0'][2]}), gegenüber "
        f"τ = 1 aber nur in {vergleich['tau1'][0]} besser (schlechter in {vergleich['tau1'][2]}). Den wahren gap hat man im Betrieb nicht; ob eine Schätzung aus den Daten ihn ersetzen kann, ist hier nicht gemessen. Wie das "
        f"beste τ mit der Datenmenge läuft, lässt sich nicht sagen: nur in {eindeutig} von 28 Fällen ist es von jedem anderen klar getrennt.\n\n"
        "**Literatur.** Fujimoto, Meger, Precup (2019), Off-Policy Deep Reinforcement Learning without Exploration (in Teilen gelesen: Satz 1 und das "
        "beschränkte Q-Learning). Hasselt (2010), Double Q-learning (in Teilen gelesen: Kurzfassung, Anfang von Abschnitt 2, Schluss).\n\n"
        "**Nicht verwechseln mit:** *Off-Policy* bei Q-Learning (der Agent fährt selbst und lernt nebenbei über eine andere Politik) oder einer "
        "Off-Policy-Bewertung. Hier wird gar nicht mehr gefahren: alles kommt aus einem festen Protokoll."
    )

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/was-im-protokoll-fehlt-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind Fahrtprotokolle aus Übergängen (Zelle, Richtung, Belohnung, nächste Zelle) und ein Startwert für nie Gefahrenes. Gesucht ist eine Politik, also je Zelle eine Richtung, und wie weit ihre eigene Schätzung am Start von ihrem wahren Wert abweicht.

| Symbol | Bedeutung |
|---|---|
| $s$, $a$ | Zelle, Richtung |
| $n(s,a)$ | Zahl der Belege im Protokoll |
| $\hat P$, $\hat R$ | gezählte Anteile der Folgezellen und mittlere Belohnung |
| $q_0$ | Startwert für Unbelegtes |
| $\tau$ | Mindestzahl Belege je Paar |
| $\gamma$ | Abzinsung, hier 0,99 |
| $\pi$ | gelernte Politik |
| $V$ | wahrer Wert einer Politik |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/was-im-protokoll-fehlt-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown("Lesehilfe: Aus dem Protokoll werden Häufigkeiten; nie gefahrene Paare behalten den Startwert und gehen so in das Maximum der Nachfolgezelle ein.")
    st.latex(r"Q_{k+1}(s,a) = \begin{cases} \hat R(s,a) + \gamma \sum_{s'} \hat P(s' \mid s,a)\, \max_{a'} Q_k(s',a') & n(s,a) \ge \tau \\ q_0 & n(s,a) < \tau \end{cases}")
    st.latex(r"\text{Überschätzung} = \max_a Q(s_0,a) - V^{\pi}(s_0), \qquad \text{gap} = \frac{V^*(s_0) - V^{\pi}(s_0)}{V^*(s_0) - V^{\text{Zufall}}(s_0)}")
    st.markdown(
        "| Zeichen | Bedeutung |\n|---|---|\n"
        "| s, a | Zelle, Richtung |\n| n(s,a) | Zahl der Belege im Protokoll |\n| P̂, R̂ | gezählte Übergänge und mittlere Belohnung |\n"
        "| q₀ | Startwert für Unbelegtes (+10, 0, −100) |\n| τ | Mindestzahl Belege (Reiter 1: τ = 1) |\n| γ | 0,99 |\n"
        "| π | die gierige Politik zu Q, bei Gleichstand nach fester Vorrangregel |\n| V | wahrer Wert einer Politik (exakt berechnet) |"
    )
    st.markdown("Kleines Beispiel zum Nachrechnen: ein Gang mit vier Zellen, Start links, Ziel rechts, γ = 0,9, jeder Schritt −1, der Schritt ins Ziel netto +1. "
                "Belegt sind 5 von 12 Paaren. Derselbe Datensatz, nur der Startwert wechselt:")
    st.dataframe(
        [{"Startwert": E.mit_vorzeichen(z["q0"], 0), "Schätzung am Start": E.zahl(z["schaetzung"]), "wahrer Wert": E.zahl(z["wert"]),
          "Überschätzung": E.mit_vorzeichen(z["ueberschaetzung"]), "Richtungen Zellen 1 bis 3": z["richtungen"]} for z in H.tabelle()],
        hide_index=True, width="stretch",
    )

with st.expander("🚧 Wo die Annahmen enden"):
    st.markdown(
        "* Alle Zahlen gelten für einen Lagerroboter auf einem 8×8-Raster mit Regalen, gezählte Modelle (kein neuronales Netz) und die vier hier erzeugten "
        "Protokollarten.\n"
        "* „Sättigt“ ist eine Aussage über das **Mittel**; einzelne Datensätze können auch nach vielen Iterationen noch wachsen.\n"
        "* Die Überschätzung ist am Startfeld gemessen, nicht als Fehler über alle Paare.\n"
        "* Die untere Schranke als Startwert setzt voraus, dass der Lerner weiß, wie schlecht es höchstens werden kann.\n"
        f"* Die Näherung ist nur bis k = {C.K_MAX} und nur mit zwei Merkmalssätzen gemessen."
    )

P.sync_query_params({"art_select": art, "n_select": n, "welt_input": int(welt_seed), "p_select": p, "dseed_input": int(dseed), "bel_radio": bel,
                     "q0_radio": q0, "tau_select": tau, "merkmal_radio": merkmale, "k_slider": k})

st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning "
    "([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
