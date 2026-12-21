"""Streamlit controls for the optional, conditional runoff model."""
import io
import json
import zipfile

import numpy as np
import pandas as pd
import streamlit as st

from transfer_model import DEFAULT, GROUPS, T1_COLS, T2_COLS, simulate, station_inputs, station_seed


@st.cache_data(show_spinner=False, max_entries=3)
def run_scenario(data, keys, rates, turnover, draws, seed):
    results, excluded = [], []
    totals = np.zeros(len(GROUPS))
    progress = st.progress(0.0)
    for i, values in enumerate(data.itertuples(index=False, name=None), 1):
        row = dict(zip(data.columns, values))
        identity = {k: row[k] for k in keys}
        try:
            first, second = station_inputs(row)
        except ValueError as exc:
            excluded.append({**identity, "Motiv": str(exc)})
        else:
            result, weights = simulate(first, second, rates, turnover, draws,
                                       station_seed(identity.values(), seed))
            totals += weights
            results.append({**identity, **result})
        if i % 250 == 0:
            progress.progress(i / len(data))
    progress.empty()
    return pd.DataFrame(results), pd.DataFrame(excluded, columns=[*keys, "Motiv"]), totals


def render_scenario(df, keys, schema_ok):
    st.subheader("Scenarii de transfer între tururi")
    if not schema_ok:
        st.warning("Simularea necesită toate cele 11 coloane de candidați T1 și cele două T2, fără duplicate.")
        return
    st.caption("Simularea folosește secțiile asociate exact, înainte de filtrele graficelor. "
               "Ipotezele inițiale sunt ilustrative. Votul individual rămâne necunoscut.")
    if not st.checkbox("Activează simularea Monte Carlo"):
        return
    st.markdown(
        "Pentru fiecare grup, alege procentul presupus pentru **George Simion**. "
        "Restul revine lui **Nicușor Dan**. Se păstrează totalul de voturi valabile din T2. "
        "Modelul pornește de la cel mai mic total valabil dintre tururi și reduce acest număr "
        "cu procentul de înlocuire. Alege aleatoriu, fără revenire, cine continuă din T1. "
        "Locurile rămase în T2 sunt intrări ipotetice. Fiecare vot se simulează independent în grupul său."
    )
    counties = st.multiselect("Județe simulate (gol pentru toate)", sorted(df["Județ"].unique()))
    subset = df[df["Județ"].isin(counties)] if counties else df
    controls = st.columns(3)
    rates = tuple(controls[i % 3].number_input(
        name + " → GS (%)", 0, 100, int(DEFAULT[i]), key=f"transfer_{i}"
    ) for i, name in enumerate(GROUPS))
    turnover = st.slider("Înlocuire suplimentară (%)", 0, 100, 0)
    draws = st.selectbox("Simulări pe secție", [500, 1000, 5000], index=1)
    seed = st.number_input("Sămânță pentru reproducere", 0, 2147483647, 2025)
    st.caption(f"{len(subset):,} perechi selectate · până la {len(subset) * draws:,} simulări. "
               "Pentru o probă rapidă selectează un județ.")
    config = dict(model="cohorte-v1", numpy=np.__version__, procente_GS=dict(zip(GROUPS, rates)),
                  inlocuire=turnover, simulari=draws, seed=seed, judete=counties)
    signature = json.dumps(config, ensure_ascii=False, indent=2)
    if st.button("Calculează scenariul", type="primary"):
        st.session_state["scenariu_activ"] = signature
    if st.session_state.get("scenariu_activ") != signature:
        return
    fields = [*keys, *T1_COLS, *T2_COLS] + [
        f"{field}_t{turn}" for turn in (1, 2)
        for field in ("voturi_valabile", "voturi_nule", "prezenta")
    ]
    with st.spinner("Simulez voturile pe secții…"):
        result, rejected, weights = run_scenario(subset[fields], keys, rates, turnover, draws, seed)
    if len(rejected):
        st.warning(f"{len(rejected)} secții excluse din simulare. Este afișat primul motiv pentru fiecare.")
        st.dataframe(rejected, hide_index=True)
        st.download_button("Descarcă excluderile", rejected.to_csv(index=False).encode("utf-8-sig"),
                           "excluderi.csv", mime="text/csv")
    if result.empty:
        st.warning("Nicio secție eligibilă pentru acest scenariu.")
        return
    outside = result["În afara intervalului"]
    left, middle, right = st.columns(3)
    left.metric("Secții simulate", f"{len(result):,}")
    middle.metric("În afara intervalului", f"{int(outside.sum()):,}")
    right.metric("Pondere secții în afara intervalului", f"{outside.mean():.2%}")
    st.info("Intervalele centrale de 95% sunt calculate separat pentru fiecare secție, cu ipoteze fixe. "
            "Pot apărea abateri și prin hazard sau prin diferențe locale de comportament. "
            "Rezultatele celor doi finaliști sunt complementare. O abatere nu indică probabilitatea unei fraude.")
    gs = weights * np.asarray(rates) / 100
    flows = pd.DataFrame({"Grup": GROUPS, "Volum estimat": weights,
                          "GS estimat": gs, "ND estimat": weights - gs})
    st.markdown("#### Transferuri estimate în scenariu")
    st.dataframe(flows.round(2), hide_index=True)
    st.markdown("#### Rezultate pe secții")
    result = result.sort_values("Diferență GS (pp)", key=lambda s: s.abs(), ascending=False)
    st.caption("Diferența în puncte procentuale este ponderea observată minus cea estimată. "
               "Pentru Nicușor Dan diferența are semn opus. Exportul include toate secțiile simulate.")
    view = result[result["În afara intervalului"]] if st.checkbox("Doar secțiile din afara intervalului") else result
    st.dataframe(view.round(3), hide_index=True)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("ipoteze.json", signature)
        for name, table in (("sectii", result), ("transferuri", flows), ("excluderi", rejected)):
            archive.writestr(name + ".csv", table.to_csv(index=False).encode("utf-8-sig"))
    st.download_button("Descarcă scenariul complet", buffer.getvalue(), "scenariu.zip", mime="application/zip")
