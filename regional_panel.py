"""Display out-of-fold estimates without mixing them into anomaly scores."""
import io
import zipfile

import pandas as pd
import streamlit as st

from concentration import compare
from regional_model import KEYS, evaluate
from transfer_model import T1_COLS, T2_COLS


@st.cache_data(show_spinner=False, max_entries=2)
def calculate(frame):
    rows = (dict(zip(frame.columns, row)) for row in frame.itertuples(index=False, name=None))
    return tuple(pd.DataFrame(data) for data in evaluate(rows))


@st.cache_data(show_spinner=False, max_entries=2)
def geographic_tables(predictions, checks):
    return {k: pd.DataFrame(v) for k, v in compare(predictions.to_dict("records"), checks).items()}


def render_regional(frame, schema_ok, checks):
    st.subheader("Estimări regionale cu validare încrucișată")
    if not schema_ok:
        st.caption("Estimarea necesită identificarea tuturor candidaților în ambele tururi.")
        return
    if not st.checkbox("Estimează automat pe secții comparabile"):
        return
    st.markdown(
        "În fiecare județ sau țară din diaspora, secțiile sunt împărțite în cinci loturi. "
        "Trei loturi estimează coeficienții, unul calibrează intervalul central de referință de 90% "
        "prin erorile absolute, iar ultimul este evaluat. Rolurile se rotesc. "
        "Modelul cunoaște totalul valabil din T2, fără a folosi împărțirea sa între finaliști în secția evaluată."
    )
    st.caption("Sunt necesare cel puțin 60 de secții eligibile pe regiune. Reperul local folosește "
               "minimum trei secții de antrenare din aceeași localitate sau țară. "
               "Comparațiile sunt administrative. O diferență față de model nu dovedește o neregulă.")
    cols = [*KEYS, *T1_COLS, *T2_COLS] + [
        f"{field}_t{turn}" for turn in (1, 2)
        for field in ("voturi_valabile", "voturi_nule", "prezenta")
    ]
    with st.spinner("Validez pe loturi separate…"):
        try:
            result, excluded, coefficients = calculate(frame[cols])
        except ArithmeticError as exc:
            st.error(str(exc))
            return
    if not excluded.empty:
        with st.expander(f"{len(excluded)} perechi excluse din estimarea regională"):
            st.dataframe(excluded, hide_index=True)
            st.download_button("Descarcă motivele", excluded.to_csv(index=False).encode("utf-8-sig"),
                               "excluderi_regionale.csv", mime="text/csv")
    if result.empty:
        st.warning("Nu există suficiente secții eligibile în aceeași regiune.")
        return
    selected = st.multiselect("Regiuni afișate", sorted(result["Regiune"].unique()))
    current = result[result["Regiune"].isin(selected)] if selected else result
    flags = current["În afara intervalului"]
    a, b, c = st.columns(3)
    a.metric("Eroare absolută medie", f"{current['Eroare absolută (pp)'].mean():.2f} pp")
    b.metric("Eroare medie a reperului", f"{current['Eroare reper regional (pp)'].mean():.2f} pp")
    c.metric("Acoperire observată", f"{1 - flags.mean():.2%}")
    st.caption(f"{len(current):,} secții evaluate · {int(flags.sum()):,} în afara intervalului. "
               "Fiecare secție are aceeași pondere. Reperul este media procentelor GS din loturile de antrenare.")
    summary = current.groupby("Regiune", as_index=False).agg(
        Sectii=("Regiune", "size"), Eroare_pp=("Eroare absolută (pp)", "mean"),
        Reper_pp=("Eroare reper regional (pp)", "mean"),
        In_afara=("În afara intervalului", "sum"))
    st.dataframe(summary.round(3), hide_index=True)
    view = current[flags] if st.checkbox("Afișează doar depășirile intervalului regional") else current
    st.dataframe(view.sort_values("Eroare absolută (pp)", ascending=False).round(3), hide_index=True)
    with st.expander("Coeficienți estimați pentru fiecare lot"):
        st.write("Regresia pe proporții limitează coeficienții la 0–100% și îi regularizează către 50%. "
                 "Un grup slab reprezentat poate avea un coeficient dominat de această ipoteză. "
                 "Datele agregate nu identifică opțiunile individuale. Creșterea netă a voturilor "
                 "valabile este tratată ca intrări, iar scăderea este proporțională între grupuri.")
        table = coefficients[coefficients["Regiune"].isin(selected)] if selected else coefficients
        st.dataframe(table.round(3), hide_index=True)
    st.subheader("Concentrare locală și suprapuneri")
    st.caption("Testele folosesc toate regiunile eligibile înainte de filtrare. Se compară localități "
               "și sectoare cu minimum 5 secții din România, în cadrul regiunii și lotului. "
               "A doua variantă ține cont și de numărul voturilor valabile T2. "
               "Valorile p sunt unilaterale. Corecția Holm se aplică separat în fiecare variantă.")
    tables = geographic_tables(result, checks)
    st.markdown("#### Suprapuneri în toate regiunile")
    st.dataframe(tables["teste_suprapunere"], hide_index=True)
    st.caption("J indică necesitatea verificării explicației din procesul-verbal. "
               "Este testată separat și poate coincide cu o neconcordanță aritmetică. "
               "R6 și R7 sunt numărate o singură dată. Semnul indică b + f − e pentru R6/R7.")
    for name, title in (("regiuni_audit", "Regiuni"), ("localitati", "Localități și sectoare"),
                        ("suprapuneri", "Secții cu depășire și observație de control")):
        data = tables[name]
        if selected and not data.empty:
            data = data[data["Regiune"].isin(selected)]
            tables[name] = data
        st.markdown("#### " + title)
        if data.empty:
            st.caption("Nicio înregistrare în selecție.")
        else:
            st.dataframe(data, hide_index=True)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in (("estimari", current), ("regiuni", summary), ("coeficienti", table), *tables.items()):
            archive.writestr(name + ".csv", data.to_csv(index=False).encode("utf-8-sig"))
    st.download_button("Descarcă toate estimările din regiunile selectate", buffer.getvalue(),
                       "estimari_regionale.zip", mime="application/zip")
