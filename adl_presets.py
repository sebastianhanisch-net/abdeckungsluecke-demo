"""Permalink (Begrenzen, Einrasten), Schnellstart-Knöpfe und Zufalls-Knopf.

Die Welt und der Datensatz stehen in der Seitenleiste, Startwert und Belohnung im ersten Reiter, τ im zweiten, Merkmale und k im dritten. Ein Schnellstart-Knopf
setzt Welt und Datensatz; die Regler in den Reitern bleiben, wie sie sind. Ausnahme: „Rest trotz Pessimist“ stellt auch Startwert −100 und Schrittkosten ein."""

import math
import random
from dataclasses import dataclass
from typing import Callable

import streamlit as st

import adl_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: Callable
    default: object
    lo: float | None = None
    hi: float | None = None


def _naechster(werte):
    """Auf den nächsten erlaubten Wert einrasten (kleinerer Wert bei Gleichstand); Rückgabe ist ein Element von `werte`."""
    def cast(value):
        x = float(value)
        if not math.isfinite(x):
            raise ValueError(value)
        return min(werte, key=lambda w: (abs(w - x), w))
    return cast


def _aus_liste(werte):
    def cast(value):
        text = str(value).strip()
        if text not in werte:
            raise ValueError(value)
        return text
    return cast


def _ganz(value):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(value)
    return int(round(x))


SETTING_SPECS = {
    "art_select": SettingSpec("art", _aus_liste(C.ARTEN), C.DEFAULT_ART),
    "n_select": SettingSpec("n", _naechster(C.NS), C.DEFAULT_N, C.NS[0], C.NS[-1]),
    "welt_input": SettingSpec("welt", _ganz, C.DEFAULT_WELT, C.SEED_MIN, C.SEED_MAX),
    "p_select": SettingSpec("p", _naechster(C.P_WERTE), C.DEFAULT_P, C.P_WERTE[0], C.P_WERTE[-1]),
    "dseed_input": SettingSpec("dseed", _ganz, C.DEFAULT_DATENSEED, C.SEED_MIN, C.SEED_MAX),
    "bel_radio": SettingSpec("bel", _aus_liste(tuple(C.BEL_NAMEN)), C.DEFAULT_BEL),
    "q0_radio": SettingSpec("q0", _naechster(C.Q0_WERTE), C.DEFAULT_Q0, min(C.Q0_WERTE), max(C.Q0_WERTE)),
    "tau_select": SettingSpec("tau", _naechster(C.TAUS), C.DEFAULT_TAU, C.TAUS[0], C.TAUS[-1]),
    "merkmal_radio": SettingSpec("merkmale", _aus_liste(C.MERKMALE), C.DEFAULT_MERKMALE),
    "k_slider": SettingSpec("k", _ganz, C.DEFAULT_K, 1, C.K_MAX),
}
PRESET_KEYS = {"welt": "welt_input", "p": "p_select", "art": "art_select", "n": "n_select", "dseed": "dseed_input"}


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, eingerastet und auf die Grenzen begrenzt; Unlesbares wird ignoriert."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if spec.lo is not None:
                value = max(spec.lo, value)
            if spec.hi is not None:
                value = min(spec.hi, value)
            st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            if state_key == "q0_radio":
                value = f"{value:g}"
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def aktives_preset():
    """Name des Schnellstarts, dessen Werte genau den aktuellen Einstellungen für Welt und Datensatz entsprechen, sonst None."""
    for name, preset in C.PRESETS.items():
        if all(st.session_state.get(state_key, SETTING_SPECS[state_key].default) == preset[key] for key, state_key in PRESET_KEYS.items()):
            return name
    return None


ZUSATZ_KEYS = {"q0": "q0_radio", "bel": "bel_radio"}      # nur, wenn der Schnellstart sie nennt; sie zählen nicht für die Hervorhebung


def apply_preset(name):
    if name in C.PRESETS:
        preset = C.PRESETS[name]
        for key, state_key in PRESET_KEYS.items():
            st.session_state[state_key] = preset[key]
        for key, state_key in ZUSATZ_KEYS.items():
            if key in preset:
                st.session_state[state_key] = preset[key]


def sidebar_presets():
    """Schnellstart-Knöpfe in der Seitenleiste; der aktive ist hervorgehoben."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(name, width="stretch", type="primary" if name == aktiv else "secondary", on_click=apply_preset, args=(name,),
                  help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}")


def randomize_welt():
    st.session_state["welt_input"] = random.randint(C.SEED_MIN, C.SEED_MAX)
