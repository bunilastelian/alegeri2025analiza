import streamlit as st
from electoral_audit import audit, SOURCE
from transfer_model import T1_COLS
from transfer_panel import render_scenario
from regional_panel import render_regional
from concentration import audit_index, RAW
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ============================================================================
# CONFIGURARE APLICAȚIE
# ============================================================================
st.set_page_config(
    page_title="Analiză Voturi Prezidențiale 2025",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="🗳️"
)

# CSS custom pentru o interfață mai prietenoasă
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
        border-bottom: 3px solid #1f77b4;
        margin-bottom: 2rem;
    }
    .info-box {
        background-color: #e3f2fd;
        border-left: 5px solid #2196f3;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        font-weight: 600;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 1rem;
    }
    .stButton>button:hover {
        background-color: #155a8a;
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="main-header">🗳️ Analiză Completă Voturi Prezidențiale 2025</div>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; font-size: 1.1rem; color: #666;">Comparație Tur 1 (multipli candidați) vs Tur 2 (doi candidați finaliști)</p>', unsafe_allow_html=True)

# ============================================================================
# SIDEBAR - INFORMAȚII ȘI SETĂRI
# ============================================================================
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/vote-badge.png", width=80)
    st.markdown("### ⚙️ Setări Analiză")
    
    with st.expander("📖 Ghid de Utilizare", expanded=False):
        st.markdown("""
        #### Cum funcționează aplicația:
        
        **Pas 1:** Încarcă cele două fișiere CSV (Tur 1 și Tur 2)
        
        **Pas 2:** Explorează statisticile generale și metrici
        
        **Pas 3:** Filtrează și analizează anomaliile
        
        **Pas 4:** Vizualizează graficele interactive
        
        **Pas 5:** Descarcă raportul complet
        
        ---
        
        #### Interpretare Metrici:
        
        **📊 Delta Voturi**: Diferența absolută între tururi
        - Pozitiv = creștere în T2
        - Negativ = scădere în T2
        
        **📈 Raport Creștere**: Voturi T2 / Voturi T1
        - > 1.0 = creștere
        - 1.0 = menținere
        - < 1.0 = scădere
        - ⚠️ Valori foarte mari pot indica mobilizare neobișnuită
        
        **🎯 Z-score**: Abatere față de medie
        - |Z| > 3 = anomalie statistică semnificativă
        - |Z| > 2 = anomalie moderată
        
        **🤖 Isolation Forest**: Algoritm ML
        - Detectează automat valori atipice
        - Bazat pe izolarea punctelor anormale
        
        **👥 Mobilizare Electorală**: 
        - Măsoară câți alegători noi au votat în T2
        - Important: În T1 voturile erau distribuite între mai mulți candidați
        - În T2 doar doi candidați => concentrare voturi
        
        **📋 Voturi Nule %**: Procentul de voturi anulate
        - Valori mari pot indica probleme la secție
        
        **➕ Liste Suplimentare %**: Alegători care nu erau pe listele permanente
        - Valori mari pot indica mobilizare sau migrație
        """)
    
    with st.expander("ℹ️ Context Electoral", expanded=False):
        st.markdown("""
        #### Diferențe între tururi:
        
        **Turul 1:**
        - Multipli candidați în competiție
        - Voturile distribuite pe spectru larg
        - Prezență variabilă per regiune
        
        **Turul 2:**
        - Doar 2 candidați finaliști
        - Alegătorii celorlalți candidați trebuie să aleagă
        - Mobilizare intensificată
        - Polarizare electorală
        
        #### De ce sunt importante aceste analize:
        
        ✅ Identifică pattern-uri neobișnuite de vot
        
        ✅ Detectează posibile erori de raportare
        
        ✅ Evidențiază mobilizarea electorală
        
        ✅ Compară comportamentul electoral între regiuni
        """)

# ============================================================================
# DESCĂRCARE FIȘIERE
# ============================================================================
st.markdown("### 📥 Pas 1: Obține Fișierele CSV")

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("""
    <div class="info-box">
        <h4>🗳️ Date Oficiale Tur 1</h4>
        <p>Rezultate cu toți candidații</p>
        <a href="https://drive.google.com/uc?export=download&id=1LiB1QDutQO-OCK-qMabMKwsklDt1gicp" target="_blank">
            <button style="background-color: #4CAF50; color: white; padding: 10px; border: none; border-radius: 5px; cursor: pointer; width: 100%;">
                📊 Descarcă Tur 1
            </button>
        </a>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-box">
        <h4>🗳️ Date Oficiale Tur 2</h4>
        <p>Rezultate cu doi finaliști</p>
        <a href="https://drive.google.com/uc?export=download&id=1rRlfKm2u3N6TckYeDteO1fPAlgoBH9bg" target="_blank">
            <button style="background-color: #2196F3; color: white; padding: 10px; border: none; border-radius: 5px; cursor: pointer; width: 100%;">
                📊 Descarcă Tur 2
            </button>
        </a>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-box">
        <h4>🌐 Sursă Oficială</h4>
        <p>Portal Autoritatea Electorală</p>
        <a href="https://prezenta.roaep.ro/prezidentiale18052025/pv/results" target="_blank">
            <button style="background-color: #FF9800; color: white; padding: 10px; border: none; border-radius: 5px; cursor: pointer; width: 100%;">
                🔗 Vizitează Portal
            </button>
        </a>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ============================================================================
# FUNCȚII UTILITARE
# ============================================================================

@st.cache_data
def detect_anomalies(df, columns, contamination="auto"):
    """Detectează anomalii folosind Isolation Forest"""
    clf = IsolationForest(contamination=contamination, random_state=42, n_estimators=100)
    anomaly_dict = {}
    
    for col in columns:
        if col in df.columns:
            df_valid = df[[col]].replace([np.inf, -np.inf], np.nan).dropna()
            if df_valid[col].nunique() > 1:
                predictions = clf.fit_predict(df_valid)
                anomaly_dict[f'Anomalie_IF_{col}'] = pd.Series(
                    predictions == -1, 
                    index=df_valid.index
                ).reindex(df.index, fill_value=False)
    
    return pd.DataFrame(anomaly_dict)

def calculate_z_scores(df, columns):
    """Calculează Z-scores pentru coloanele specificate"""
    z_scores = {}
    for col in columns:
        if col in df.columns:
            mean_val = df[col].mean()
            std_val = df[col].std()
            if std_val > 0:
                z_scores[f'Zscore_{col}'] = (df[col] - mean_val) / std_val
            else:
                z_scores[f'Zscore_{col}'] = pd.Series(0.0, index=df.index)
    return pd.DataFrame(z_scores)

def validate_csv_structure(df, required_cols, file_name):
    """Validează structura CSV și returnează raport"""
    issues = []
    warnings = []
    
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        issues.append(f"❌ Coloane lipsă: {', '.join(missing)}")
    
    if len(df) == 0:
        issues.append(f"❌ Fișierul {file_name} este gol")
        return issues, warnings
    
    critical_cols = ['cod_secție', 'GS_voturi', 'ND_voturi']
    for col in critical_cols:
        if col in df.columns:
            null_count = df[col].isnull().sum()
            if null_count > 0:
                warnings.append(f"⚠️ {col}: {null_count} valori lipsă")
    
    return issues, warnings

def validate_data_consistency(df, tur_name):
    """Validează consistența datelor și returnează raport"""
    issues = []
    
    if all(col in df.columns for col in ['prezenta', 'prezenta_lista_permanenta', 'prezenta_lista_suplimentara']):
        inconsistent = df[df['prezenta'] < df['prezenta_lista_permanenta'] + df['prezenta_lista_suplimentara']]
        if len(inconsistent) > 0:
            issues.append(f"⚠️ {tur_name}: {len(inconsistent)} secții cu inconsistențe în prezență")
    
    if all(col in df.columns for col in ['voturi_valabile', 'voturi_nule', 'prezenta']):
        inconsistent = df[df['voturi_valabile'] + df['voturi_nule'] > df['prezenta']]
        if len(inconsistent) > 0:
            issues.append(f"⚠️ {tur_name}: {len(inconsistent)} secții unde voturile depășesc prezența")
    
    numeric_cols = ['alegatori_inscrisi', 'prezenta', 'voturi_valabile', 'voturi_nule', 'GS_voturi', 'ND_voturi']
    for col in numeric_cols:
        if col in df.columns:
            negative = (df[col] < 0).sum()
            if negative > 0:
                issues.append(f"⚠️ {tur_name}: {col} are {negative} valori negative")
    
    return issues

# ============================================================================
# ÎNCĂRCARE FIȘIERE
# ============================================================================

st.markdown("### 📤 Pas 2: Încarcă Fișierele CSV")

col1, col2 = st.columns(2)
with col1:
    uploaded_file1 = st.file_uploader(
        "🗳️ Încarcă CSV Tur 1 (Multipli candidați)", 
        type=["csv"],
        help="Selectează fișierul cu rezultatele din primul tur"
    )
with col2:
    uploaded_file2 = st.file_uploader(
        "🗳️ Încarcă CSV Tur 2 (Doi finaliști)", 
        type=["csv"],
        help="Selectează fișierul cu rezultatele din al doilea tur"
    )

if not uploaded_file1 or not uploaded_file2:
    st.info("👆 Încarcă ambele fișiere CSV pentru a începe analiza")
    st.stop()
# ============================================================================
# PROCESARE DATE
# ============================================================================

try:
    df1 = pd.read_csv(uploaded_file1, encoding='utf-8')
    df2 = pd.read_csv(uploaded_file2, encoding='utf-8')
except UnicodeDecodeError:
    try:
        uploaded_file1.seek(0)
        uploaded_file2.seek(0)
        df1 = pd.read_csv(uploaded_file1, encoding='latin-1')
        df2 = pd.read_csv(uploaded_file2, encoding='latin-1')
        st.warning("⚠️ Fișierele au fost încărcate cu encoding latin-1")
    except Exception as e:
        st.error(f"❌ Eroare la citirea fișierelor: {e}")
        st.stop()
except Exception as e:
    st.error(f"❌ Eroare la citirea fișierelor: {e}")
    st.stop()

df1.columns = df1.columns.str.strip()
df2.columns = df2.columns.str.strip()

@st.cache_data(show_spinner=False)
def audit_csv(frame, turn):
    columns = list(frame.columns)
    rows = (dict(zip(columns, values)) for values in frame.itertuples(index=False, name=None))
    return audit(rows, columns, turn)


st.subheader("Control aritmetic înainte de asocierea secțiilor")
st.caption("Toate rândurile încărcate, inclusiv eventualele duplicate. Verifică separat secțiile fără corespondent. "
           "R6 și R7 sunt echivalente matematic. O abatere nu stabilește cauza.")
st.markdown(f"[Relațiile de control pentru scrutinul din 2025]({SOURCE})")
checks = []
schema_ok = True
for turn, frame in enumerate((df1, df2), 1):
    if "report_stage_code" in frame.columns:
        stages = ", ".join(sorted(frame["report_stage_code"].dropna().astype(str).unique()))
        st.caption(f"Turul {turn} · codul etapei din CSV — {stages}. Verifică versiunea înainte de publicare.")
    report = audit_csv(frame, turn)
    identities = list(frame.reindex(columns=list(RAW)).itertuples(index=False, name=None))
    checks.append(audit_index(identities, report))
    schema_ok = schema_ok and not report["absent"] and not report["unknown"]
    with st.expander(f"Turul {turn} · {report['count']} rânduri · {len(report['details'])} observații",
                     expanded=bool(report["details"] or report["absent"] or report["unknown"])):
        if report["missing"]:
            st.warning("Câmpuri indisponibile pentru unele reguli — " + ", ".join(report["missing"]))
        if report["absent"] or report["unknown"]:
            st.warning("E04 nu poate fi verificată. Candidați lipsă — " +
                       (", ".join(report["absent"]) or "niciunul") +
                       ". Coloane neidentificate sau duplicate — " +
                       (", ".join(report["unknown"]) or "niciuna"))
        st.dataframe(pd.DataFrame(report["summary"]), hide_index=True)
        if report["details"]:
            findings = pd.DataFrame(report["details"])
            st.caption("Diferența este partea stângă minus partea dreaptă. J indică buletine lipsă față de prezență.")
            st.dataframe(findings, hide_index=True)
            st.download_button(f"Descarcă observațiile T{turn}", findings.to_csv(index=False).encode("utf-8-sig"),
                               f"observatii_T{turn}.csv", mime="text/csv")
        if report["complete"]:
            results = pd.DataFrame(report["totals"].items(), columns=["Candidat", "Voturi"])
            total = results["Voturi"].sum()
            if total:
                results["% din voturile identificate"] = (100 * results["Voturi"] / total).round(3)
            st.caption(f"Totaluri brute pentru candidații identificați din {report['complete']} rânduri "
                       "cu toate valorile identificate disponibile. Pot include rânduri cu abateri.")
            results = results.sort_values("Voturi", ascending=False)
            st.dataframe(results, hide_index=True)
            st.download_button(f"Descarcă rezultatele T{turn}", results.to_csv(index=False).encode("utf-8-sig"),
                               f"candidati_T{turn}.csv", mime="text/csv")
    frame.rename(columns={col: name + "-voturi" for name, col in report["headers"].items()}, inplace=True)

rename_map = {
    'precinct_county_name': 'Județ',
    'precinct_county_nce': 'Cod_Județ',
    'precinct_name': 'Secție',
    'precinct_nr': 'cod_secție',
    'uat_name': 'Localitate',
    'GEORGE-NICOLAE SIMION-voturi': 'GS_voturi',
    'NICUȘOR-DANIEL DAN-voturi': 'ND_voturi',
    'a': 'alegatori_inscrisi',
    'b': 'prezenta',
    'b1': 'prezenta_lista_permanenta',
    'b2': 'prezenta_lista_suplimentara',
    'c': 'voturi_valabile',
    'd': 'voturi_nule'
}

df1 = df1.rename(columns={k: v for k, v in rename_map.items() if k in df1.columns})
df2 = df2.rename(columns={k: v for k, v in rename_map.items() if k in df2.columns})

required_cols = ['cod_secție', 'Județ', 'Localitate', 'Secție', 'alegatori_inscrisi', 
                 'prezenta', 'voturi_valabile', 'voturi_nule', 'GS_voturi', 'ND_voturi']

st.markdown("### ✅ Pas 3: Validare Date")

issues_t1, warnings_t1 = validate_csv_structure(df1, required_cols, "Tur 1")
issues_t2, warnings_t2 = validate_csv_structure(df2, required_cols, "Tur 2")

if issues_t1 or issues_t2:
    st.error("### ❌ Probleme Critice Detectate")
    for issue in issues_t1 + issues_t2:
        st.error(issue)
    st.stop()

if warnings_t1 or warnings_t2:
    with st.expander("⚠️ Avertismente (click pentru detalii)", expanded=False):
        for warning in warnings_t1 + warnings_t2:
            st.warning(warning)

optional_cols = ['prezenta_lista_permanenta', 'prezenta_lista_suplimentara']
df1_clean, df2_clean = [
    source.reindex(columns=required_cols + optional_cols).copy()
    for source in (df1, df2)
]

if schema_ok:
    for col in T1_COLS[1:-1]:
        df1_clean[col] = df1[col]

numeric_cols = ['alegatori_inscrisi', 'prezenta', 'prezenta_lista_permanenta', 
                'prezenta_lista_suplimentara', 'voturi_valabile', 'voturi_nule', 
                'GS_voturi', 'ND_voturi']

for df in [df1_clean, df2_clean]:
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    invalid = df[numeric_cols].isin([np.inf, -np.inf]) | (df[numeric_cols] < 0)
    if invalid.any().any():
        st.error("Valori negative sau infinite în datele electorale. Verifică fișierele.")
        st.stop()
consistency_issues = validate_data_consistency(df1_clean, "Tur 1") + \
                     validate_data_consistency(df2_clean, "Tur 2")

if consistency_issues:
    with st.expander("⚠️ Probleme de Consistență Detectate", expanded=True):
        for issue in consistency_issues:
            st.warning(issue)

merge_keys = ['cod_secție', 'Județ', 'Localitate', 'Secție']
for turn, frame in enumerate((df1_clean, df2_clean), start=1):
    bad_keys = frame[merge_keys].isna().any(axis=1) | frame.duplicated(merge_keys, keep=False)
    if bad_keys.any():
        st.error(f"Turul {turn} are {bad_keys.sum()} rânduri cu chei incomplete sau duplicate.")
        st.dataframe(frame.loc[bad_keys, merge_keys])
        st.stop()

joined = pd.merge(df1_clean, df2_clean, on=merge_keys, suffixes=('_t1', '_t2'),
                  how='outer', validate='one_to_one', indicator=True)
unmatched = joined.loc[joined['_merge'] != 'both', merge_keys + ['_merge']].copy()
if not unmatched.empty:
    unmatched['_merge'] = unmatched['_merge'].map({'left_only': 'Doar T1', 'right_only': 'Doar T2', 'both': 'Ambele'})
    st.warning(f"{len(unmatched)} rânduri fără corespondent. Analiza include doar perechile exacte.")
    st.dataframe(unmatched)
    st.download_button("Descarcă secțiile fără corespondent", unmatched.to_csv(index=False).encode("utf-8-sig"), "nepotriviri.csv")

df = joined.loc[joined['_merge'] == 'both'].drop(columns='_merge').copy()
essential = [f"{col}_{turn}" for col in numeric_cols if col not in optional_cols for turn in ('t1', 't2')]
incomplete = df[essential].isna().any(axis=1)
if incomplete.any():
    st.warning(f"{incomplete.sum()} perechi cu valori numerice incomplete au fost excluse.")
    st.dataframe(df.loc[incomplete, merge_keys])
df = df.loc[~incomplete].reset_index(drop=True)
if df.empty or df['prezenta_t1'].sum() == 0 or (df['GS_voturi_t2'] + df['ND_voturi_t2']).sum() == 0:
    st.error("Date insuficiente pentru raport. Verifică secțiile comune, prezența și voturile.")
    st.stop()
coverage = f"{len(df)} perechi analizate din {len(df1)} rânduri T1 și {len(df2)} rânduri T2"
st.info(coverage)
render_regional(df, schema_ok, checks)
render_scenario(df, merge_keys, schema_ok)

# ============================================================================
# CALCULE METRICI
# ============================================================================

st.markdown("### 📊 Pas 4: Calcul Metrici și Indicatori")

with st.spinner("Se calculează metricile..."):
    df['Delta_GS'] = df['GS_voturi_t2'] - df['GS_voturi_t1']
    df['Ratio_GS'] = df['GS_voturi_t2'] / df['GS_voturi_t1'].replace(0, np.nan)
    df['Crestere_din_0_GS'] = (df['GS_voturi_t1'] == 0) & (df['GS_voturi_t2'] > 0)
    
    df['Delta_ND'] = df['ND_voturi_t2'] - df['ND_voturi_t1']
    df['Ratio_ND'] = df['ND_voturi_t2'] / df['ND_voturi_t1'].replace(0, np.nan)
    df['Crestere_din_0_ND'] = (df['ND_voturi_t1'] == 0) & (df['ND_voturi_t2'] > 0)
    
    if 'alegatori_inscrisi_t1' in df.columns and 'prezenta_t1' in df.columns:
        df['Participare_t1'] = df['prezenta_t1'] / df['alegatori_inscrisi_t1'].replace(0, np.nan)
        df['Participare_t2'] = df['prezenta_t2'] / df['alegatori_inscrisi_t2'].replace(0, np.nan)
        df['Delta_Participare'] = df['Participare_t2'] - df['Participare_t1']
        df['Delta_Prezenta_Abs'] = df['prezenta_t2'] - df['prezenta_t1']
    
    df['Mobilizare_Electorala'] = df['Delta_Prezenta_Abs']
    
    if 'voturi_nule_t2' in df.columns and 'voturi_valabile_t2' in df.columns:
        df['Voturi_nule_pct'] = df['voturi_nule_t2'] / (
            df['voturi_valabile_t2'] + df['voturi_nule_t2']
        ).replace(0, np.nan) * 100
    
    if 'prezenta_lista_suplimentara_t2' in df.columns and 'prezenta_t2' in df.columns:
        df['Liste_suplimentare_pct'] = df['prezenta_lista_suplimentara_t2'] / \
                                        df['prezenta_t2'].replace(0, np.nan) * 100
    
    df['Total_finalisti_t2'] = df['GS_voturi_t2'] + df['ND_voturi_t2']
    df['Concentrare_voturi_pct'] = df['Total_finalisti_t2'] / \
                                    df['voturi_valabile_t2'].replace(0, np.nan) * 100

st.success("✅ Metrici calculate cu succes!")

# ============================================================================
# DETECTARE ANOMALII
# ============================================================================

st.markdown("### 🔍 Pas 5: Detectare Anomalii")

col1, col2 = st.columns(2)
with col1:
    manual = st.checkbox("Setează o fracție de anomalii", value=False)
    contamination = st.slider("Fracție pe indicator", 0.01, 0.15, 0.05, 0.01) if manual else "auto"
    threshold_label = f"{contamination:.2%}" if manual else "automat"
    st.caption("Scorul numără semnale statistice corelate. Nu estimează probabilitatea unei fraude.")
with col2:
    z_threshold = st.slider(
        "🎚️ Prag Z-score", 
        1.5, 5.0, 3.0, 0.1,
        help="Numărul de deviatii standard pentru a considera o valoare anomalie"
    )

with st.spinner("Se detectează anomaliile..."):
    anomaly_cols = ['Delta_GS', 'Delta_ND', 'Ratio_GS', 'Ratio_ND']
    if 'Delta_Participare' in df.columns:
        anomaly_cols.append('Delta_Participare')
    if 'Voturi_nule_pct' in df.columns:
        anomaly_cols.append('Voturi_nule_pct')
    if df['Liste_suplimentare_pct'].notna().any():
        anomaly_cols.append('Liste_suplimentare_pct')
    if 'Mobilizare_Electorala' in df.columns:
        anomaly_cols.append('Mobilizare_Electorala')
    
    anomaly_df = detect_anomalies(df, anomaly_cols, contamination)
    df = pd.concat([df, anomaly_df], axis=1)
    
    z_score_df = calculate_z_scores(df, anomaly_cols)
    df = pd.concat([df, z_score_df], axis=1)
    
    for col in anomaly_cols:
        if f'Zscore_{col}' in df.columns:
            df[f'Anomalie_Z_{col}'] = df[f'Zscore_{col}'].abs() > z_threshold
    
    anomaly_if_cols = [col for col in df.columns if col.startswith('Anomalie_IF_')]
    anomaly_z_cols = [col for col in df.columns if col.startswith('Anomalie_Z_')]
    
    df['Scor_Anomalie_Total'] = df[anomaly_if_cols + anomaly_z_cols].sum(axis=1)
    df['Nivel_Suspiciune'] = pd.cut(
        df['Scor_Anomalie_Total'],
        bins=[-1, 0, 2, 4, 100],
        labels=['Normal', 'Ușoară', 'Moderată', 'Ridicată']
    )

st.success("✅ Anomalii detectate!")

# ============================================================================
# STATISTICI SUMARE
# ============================================================================

st.markdown("---")
st.markdown("## 📈 Dashboard Statistic Complet")

st.markdown("### 🎯 Metrici Generale")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "📊 Total Secții",
        f"{len(df):,}",
        help="Numărul total de secții analizate"
    )
with col2:
    total_voters_t1 = df['prezenta_t1'].sum()
    st.metric(
        "👥 Votanți Tur 1",
        f"{total_voters_t1:,.0f}",
        help="Total alegători prezenți în turul 1"
    )
with col3:
    total_voters_t2 = df['prezenta_t2'].sum()
    delta_voters = total_voters_t2 - total_voters_t1
    st.metric(
        "👥 Votanți Tur 2",
        f"{total_voters_t2:,.0f}",
        delta=f"{delta_voters:,.0f}",
        help="Total alegători prezenți în turul 2"
    )
with col4:
    avg_participation_change = df['Delta_Participare'].mean() * 100
    st.metric(
        "📊 Δ Participare Medie",
        f"{avg_participation_change:.2f}%",
        help="Schimbarea medie a ratei de participare"
    )

st.markdown("### 🗳️ Rezultate Candidați")
col1, col2, col3, col4 = st.columns(4)

with col1:
    total_gs_t1 = df['GS_voturi_t1'].sum()
    st.metric(
        "🔵 GS - Tur 1",
        f"{total_gs_t1:,.0f}",
        help="Total voturi George Simion în turul 1"
    )
with col2:
    total_gs_t2 = df['GS_voturi_t2'].sum()
    delta_gs = total_gs_t2 - total_gs_t1
    pct_gs = (delta_gs / total_gs_t1 * 100) if total_gs_t1 > 0 else 0
    st.metric(
        "🔵 GS - Tur 2",
        f"{total_gs_t2:,.0f}",
        delta=f"{delta_gs:,.0f} ({pct_gs:+.1f}%)",
        help="Total voturi George Simion în turul 2"
    )
with col3:
    total_nd_t1 = df['ND_voturi_t1'].sum()
    st.metric(
        "🔴 ND - Tur 1",
        f"{total_nd_t1:,.0f}",
        help="Total voturi Nicușor Dan în turul 1"
    )
with col4:
    total_nd_t2 = df['ND_voturi_t2'].sum()
    delta_nd = total_nd_t2 - total_nd_t1
    pct_nd = (delta_nd / total_nd_t1 * 100) if total_nd_t1 > 0 else 0
    st.metric(
        "🔴 ND - Tur 2",
        f"{total_nd_t2:,.0f}",
        delta=f"{delta_nd:,.0f} ({pct_nd:+.1f}%)",
        help="Total voturi Nicușor Dan în turul 2"
    )

st.markdown("### 🚨 Detectare Anomalii")
col1, col2, col3, col4 = st.columns(4)

with col1:
    normal_count = (df['Nivel_Suspiciune'] == 'Normal').sum()
    normal_pct = normal_count / len(df) * 100
    st.metric(
        "✅ Secții Normale",
        f"{normal_count:,}",
        delta=f"{normal_pct:.1f}%",
        help="Secții fără anomalii detectate"
    )
with col2:
    low_count = (df['Nivel_Suspiciune'] == 'Ușoară').sum()
    low_pct = low_count / len(df) * 100
    st.metric(
        "⚠️ Suspiciune Ușoară",
        f"{low_count:,}",
        delta=f"{low_pct:.1f}%",
        delta_color="off",
        help="Secții cu anomalii minore"
    )
with col3:
    med_count = (df['Nivel_Suspiciune'] == 'Moderată').sum()
    med_pct = med_count / len(df) * 100
    st.metric(
        "⚠️ Suspiciune Moderată",
        f"{med_count:,}",
        delta=f"{med_pct:.1f}%",
        delta_color="inverse",
        help="Secții cu multiple anomalii"
    )
with col4:
    high_count = (df['Nivel_Suspiciune'] == 'Ridicată').sum()
    high_pct = high_count / len(df) * 100
    st.metric(
        "🚨 Suspiciune Ridicată",
        f"{high_count:,}",
        delta=f"{high_pct:.1f}%",
        delta_color="inverse",
        help="Secții cu anomalii severe"
    )

st.markdown("### 📋 Alte Indicatori")
col1, col2, col3, col4 = st.columns(4)

with col1:
    avg_null_votes = df['Voturi_nule_pct'].mean() if 'Voturi_nule_pct' in df.columns else 0
    st.metric(
        "📋 Voturi Nule (medie)",
        f"{avg_null_votes:.2f}%",
        help="Procentul mediu de voturi nule în turul 2"
    )
with col2:
    suppl = df['Liste_suplimentare_pct']
    suppl_label = f"{suppl.mean():.2f}% ({suppl.count()}/{len(df)} secții)" if suppl.count() else "indisponibil"
    suppl_note = "Date insuficiente pentru pragul listelor suplimentare"
    if suppl.count() > 1:
        suppl_note = f"Verificare secții cu liste suplimentare peste {suppl.mean() + 2 * suppl.std():.1f}%"
    st.metric(
        "➕ Liste Suplimentare (medie)",
        f"{suppl_label}",
        help="Procentul mediu de alegători din liste suplimentare"
    )
with col3:
    sectii_crestere_0_gs = df['Crestere_din_0_GS'].sum()
    st.metric(
        "🔵 GS: Creștere din 0",
        f"{sectii_crestere_0_gs:,}",
        help="Secții unde GS a avut 0 voturi în T1 dar voturi în T2"
    )
with col4:
    sectii_crestere_0_nd = df['Crestere_din_0_ND'].sum()
    st.metric(
        "🔴 ND: Creștere din 0",
        f"{sectii_crestere_0_nd:,}",
        help="Secții unde ND a avut 0 voturi în T1 dar voturi în T2"
    )
# ============================================================================
# GRAFICE INTERACTIVE
# ============================================================================

st.markdown("---")
st.markdown("## 📊 Vizualizări Interactive")

st.markdown("### ⚙️ Setări Vizualizare")
col1, col2, col3 = st.columns(3)

with col1:
    agregare = st.selectbox(
        "📍 Nivel Agregare",
        options=['Secție', 'Localitate', 'Județ'],
        help="Alege nivelul de agregare pentru analiză"
    )

with col2:
    max_points = st.slider(
        "🎯 Puncte Maxime în Grafic",
        min_value=100,
        max_value=5000,
        value=1000,
        step=100,
        help="Limitează numărul de puncte pentru performanță"
    )

with col3:
    use_log_scale = st.checkbox(
        "📈 Scară Logaritmică",
        value=True,
        help="Folosește scară logaritmică pentru rapoarte"
    )

# Agregare date
if agregare == 'Secție':
    df_agg = df.copy()
    group_cols = ['cod_secție', 'Secție', 'Localitate', 'Județ']
else:
    group = ['Localitate', 'Județ'] if agregare == 'Localitate' else ['Județ']
    
    agg_dict = {
        'Delta_GS': 'sum',
        'Delta_ND': 'sum',
        'GS_voturi_t1': 'sum',
        'GS_voturi_t2': 'sum',
        'ND_voturi_t1': 'sum',
        'ND_voturi_t2': 'sum',
        'prezenta_t1': 'sum',
        'prezenta_t2': 'sum',
        'Mobilizare_Electorala': 'sum',
        'Scor_Anomalie_Total': 'mean'
    }
    
    for col in ('alegatori_inscrisi_t1', 'alegatori_inscrisi_t2', 'voturi_nule_t2', 'voturi_valabile_t2'):
        agg_dict[col] = 'sum'
    agg_dict['prezenta_lista_suplimentara_t2'] = lambda x: x.sum(skipna=False)
    df_agg = df.groupby(group, as_index=False).agg(agg_dict)
    df_agg['Delta_Participare'] = (
        df_agg['prezenta_t2'] / df_agg['alegatori_inscrisi_t2'].replace(0, np.nan)
        - df_agg['prezenta_t1'] / df_agg['alegatori_inscrisi_t1'].replace(0, np.nan)
    )
    ballots = df_agg['voturi_valabile_t2'] + df_agg['voturi_nule_t2']
    df_agg['Voturi_nule_pct'] = 100 * df_agg['voturi_nule_t2'] / ballots.replace(0, np.nan)
    df_agg['Liste_suplimentare_pct'] = 100 * df_agg['prezenta_lista_suplimentara_t2'] / df_agg['prezenta_t2'].replace(0, np.nan)
    
    # Recalculare rapoarte după agregare
    df_agg['Ratio_GS'] = df_agg['GS_voturi_t2'] / df_agg['GS_voturi_t1'].replace(0, np.nan)
    df_agg['Ratio_ND'] = df_agg['ND_voturi_t2'] / df_agg['ND_voturi_t1'].replace(0, np.nan)
    
    # FIX: Recalculăm Nivel_Suspiciune după agregare
    df_agg['Nivel_Suspiciune'] = pd.cut(
        df_agg['Scor_Anomalie_Total'],
        bins=[-1, 0, 2, 4, 100],
        labels=['Normal', 'Ușoară', 'Moderată', 'Ridicată']
    )
    
    group_cols = group

st.markdown("### 🔍 Filtre și Selecție Date")

col1, col2 = st.columns(2)

with col1:
    judete_selectate = st.multiselect(
        "🗺️ Filtrează după Județ",
        options=sorted(df_agg['Județ'].unique()),
        default=[],
        help="Lasă gol pentru toate județele"
    )

with col2:
    nivel_suspiciune = st.multiselect(
        "🚨 Filtrează după Nivel Suspiciune",
        options=['Normal', 'Ușoară', 'Moderată', 'Ridicată'],
        default=[],
        help="Lasă gol pentru toate nivelurile"
    )

df_filtered = df_agg.copy()

if judete_selectate:
    df_filtered = df_filtered[df_filtered['Județ'].isin(judete_selectate)]

if nivel_suspiciune and 'Nivel_Suspiciune' in df_filtered.columns:
    df_filtered = df_filtered[df_filtered['Nivel_Suspiciune'].isin(nivel_suspiciune)]

if len(df_filtered) > max_points:
    st.info(f"Graficele folosesc primele {max_points} rânduri. Tabelul și exporturile includ toate rezultatele filtrate.")

st.info(f"📊 Se afișează **{len(df_filtered):,}** {agregare.lower()} din total **{len(df_agg):,}**")

# ============================================================================
# GRAFIC 1: RAPOARTE CREȘTERE
# ============================================================================

st.markdown("### 📈 Grafic 1: Rapoarte de Creștere Voturi (Tur 2 / Tur 1)")

df_plot = df_filtered.head(max_points).copy()
df_plot['label'] = df_plot[group_cols].astype(str).apply(lambda row: ' - '.join(row), axis=1) if len(df_plot) else pd.Series(dtype=str)

fig1 = make_subplots(
    rows=1, cols=2,
    subplot_titles=('🔵 George Simion', '🔴 Nicușor Dan'),
    horizontal_spacing=0.1
)

fig1.add_trace(
    go.Scatter(
        x=df_plot['label'],
        y=df_plot['Ratio_GS'],
        mode='markers',
        name='GS',
        marker=dict(
            size=8,
            color=df_plot['Scor_Anomalie_Total'] if 'Scor_Anomalie_Total' in df_plot.columns else 'blue',
            colorscale='Blues',
            showscale=True,
            colorbar=dict(title="Scor<br>Anomalie", x=0.46),
            line=dict(width=0.5, color='darkblue')
        ),
        hovertemplate='<b>%{x}</b><br>Raport: %{y:.2f}<br><extra></extra>'
    ),
    row=1, col=1
)

fig1.add_trace(
    go.Scatter(
        x=df_plot['label'],
        y=df_plot['Ratio_ND'],
        mode='markers',
        name='ND',
        marker=dict(
            size=8,
            color=df_plot['Scor_Anomalie_Total'] if 'Scor_Anomalie_Total' in df_plot.columns else 'red',
            colorscale='Reds',
            showscale=True,
            colorbar=dict(title="Scor<br>Anomalie", x=1.02),
            line=dict(width=0.5, color='darkred')
        ),
        hovertemplate='<b>%{x}</b><br>Raport: %{y:.2f}<br><extra></extra>'
    ),
    row=1, col=2
)

fig1.add_hline(y=1, line_dash="dash", line_color="gray", opacity=0.5, row=1, col=1)
fig1.add_hline(y=1, line_dash="dash", line_color="gray", opacity=0.5, row=1, col=2)

fig1.update_xaxes(showticklabels=False, title_text=agregare, row=1, col=1)
fig1.update_xaxes(showticklabels=False, title_text=agregare, row=1, col=2)

if use_log_scale:
    fig1.update_yaxes(type="log", title_text="Raport Creștere (log)", row=1, col=1)
    fig1.update_yaxes(type="log", title_text="Raport Creștere (log)", row=1, col=2)
else:
    fig1.update_yaxes(title_text="Raport Creștere", row=1, col=1)
    fig1.update_yaxes(title_text="Raport Creștere", row=1, col=2)

fig1.update_layout(
    height=600,
    showlegend=False,
    title_text=f"Comparație Rapoarte Creștere pe {agregare}",
    title_x=0.5,
    hovermode='closest'
)

st.plotly_chart(fig1, use_container_width=True)

with st.expander("ℹ️ Cum se interpretează acest grafic?"):
    st.markdown("""
    - **Raport = 1.0**: Candidatul a obținut exact același număr de voturi în ambele tururi
    - **Raport > 1.0**: Candidatul a crescut voturile în turul 2
    - **Raport < 1.0**: Candidatul a scăzut voturile în turul 2
    - **Culori mai intense**: Scor de anomalie mai mare (mai multe tipuri de anomalii detectate)
    - **Linia punctată gri**: Reprezintă menținerea voturilor (raport = 1.0)
    
    💡 **Important**: În Turul 1 voturile erau distribuite pe mai mulți candidați. 
    Creșteri mari sunt normale când alegătorii altor candidați votează acum cu unul din cei 2 finaliști.
    """)

# ============================================================================
# GRAFIC 2: MOBILIZARE ELECTORALĂ
# ============================================================================

st.markdown("### 👥 Grafic 2: Mobilizare Electorală și Delta Voturi")

fig2 = make_subplots(
    rows=2, cols=2,
    subplot_titles=(
        '📊 Delta Voturi GS (absolut)',
        '📊 Delta Voturi ND (absolut)',
        '👥 Mobilizare Electorală',
        '📋 Comparație Deltas'
    ),
    vertical_spacing=0.15,
    horizontal_spacing=0.1
)

fig2.add_trace(
    go.Bar(
        x=df_plot['label'],
        y=df_plot['Delta_GS'],
        name='Delta GS',
        marker_color='lightblue',
        hovertemplate='<b>%{x}</b><br>Delta: %{y:,.0f}<br><extra></extra>'
    ),
    row=1, col=1
)

fig2.add_trace(
    go.Bar(
        x=df_plot['label'],
        y=df_plot['Delta_ND'],
        name='Delta ND',
        marker_color='lightcoral',
        hovertemplate='<b>%{x}</b><br>Delta: %{y:,.0f}<br><extra></extra>'
    ),
    row=1, col=2
)

if 'Mobilizare_Electorala' in df_plot.columns:
    fig2.add_trace(
        go.Bar(
            x=df_plot['label'],
            y=df_plot['Mobilizare_Electorala'],
            name='Mobilizare',
            marker_color='lightgreen',
            hovertemplate='<b>%{x}</b><br>Alegători noi: %{y:,.0f}<br><extra></extra>'
        ),
        row=2, col=1
    )

fig2.add_trace(
    go.Scatter(
        x=df_plot['Delta_GS'],
        y=df_plot['Delta_ND'],
        mode='markers',
        name='Comparație',
        marker=dict(
            size=10,
            color=df_plot['Mobilizare_Electorala'] if 'Mobilizare_Electorala' in df_plot.columns else 'purple',
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Mobilizare", x=1.15, y=0.25, len=0.4),
            line=dict(width=0.5, color='black')
        ),
        text=df_plot['label'],
        hovertemplate='<b>%{text}</b><br>Delta GS: %{x:,.0f}<br>Delta ND: %{y:,.0f}<br><extra></extra>'
    ),
    row=2, col=2
)

for i in range(1, 3):
    for j in range(1, 3):
        fig2.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.3, row=i, col=j)

fig2.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.3, row=2, col=2)

for i in range(1, 3):
    for j in range(1, 3):
        fig2.update_xaxes(showticklabels=False, row=i, col=j)

fig2.update_xaxes(title_text="Delta GS", showticklabels=True, row=2, col=2)
fig2.update_yaxes(title_text="Delta Voturi", row=1, col=1)
fig2.update_yaxes(title_text="Delta Voturi", row=1, col=2)
fig2.update_yaxes(title_text="Alegători Noi", row=2, col=1)
fig2.update_yaxes(title_text="Delta ND", row=2, col=2)

fig2.update_layout(
    height=900,
    showlegend=False,
    title_text="Analiză Mobilizare și Dinamică Electorală",
    title_x=0.5
)

st.plotly_chart(fig2, use_container_width=True)

# ============================================================================
# TABEL DETALIAT
# ============================================================================

st.markdown("---")
st.markdown("## 📋 Tabel Detaliat cu Date")

# FIX: Construim display_cols bazat pe coloanele disponibile
display_cols = []

# Adăugăm coloanele de grupare disponibile
for col in group_cols:
    if col in df_filtered.columns:
        display_cols.append(col)

# Adăugăm coloanele de date
data_cols = [
    'GS_voturi_t1', 'GS_voturi_t2', 'Delta_GS', 'Ratio_GS',
    'ND_voturi_t1', 'ND_voturi_t2', 'Delta_ND', 'Ratio_ND',
    'prezenta_t1', 'prezenta_t2', 'Delta_Participare',
    'Mobilizare_Electorala', 'Voturi_nule_pct', 
    'Liste_suplimentare_pct', 'Scor_Anomalie_Total', 'Nivel_Suspiciune'
]

for col in data_cols:
    if col in df_filtered.columns:
        display_cols.append(col)

sort_by = st.selectbox(
    "📊 Sortează după",
    options=[col for col in ['Scor_Anomalie_Total', 'Delta_GS', 'Delta_ND', 'Ratio_GS', 'Ratio_ND', 'Mobilizare_Electorala'] if col in df_filtered.columns],
    help="Alege criteriul de sortare"
)

sort_order = st.radio("Ordine", options=['Descrescător', 'Crescător'], horizontal=True)
ascending = sort_order == 'Crescător'

if sort_by in df_filtered.columns:
    df_display = df_filtered[display_cols].sort_values(by=sort_by, ascending=ascending)
else:
    df_display = df_filtered[display_cols]

st.dataframe(df_display, use_container_width=True, height=400)

# ============================================================================
# EXPORT DATE
# ============================================================================

st.markdown("### 💾 Export Date")

col1, col2 = st.columns(2)

with col1:
    csv_full = df_display.to_csv(index=False).encode('utf-8-sig')
    st.download_button(
        label="📥 Descarcă Tabel Complet (CSV)",
        data=csv_full,
        file_name=f"analiza_voturi_{agregare.lower()}_complet.csv",
        mime="text/csv",
        help="Descarcă toate datele filtrate în format CSV"
    )

with col2:
    if 'Nivel_Suspiciune' in df_filtered.columns:
        df_anomalii = df_filtered[df_filtered['Nivel_Suspiciune'].isin(['Moderată', 'Ridicată'])]
        if len(df_anomalii) > 0:
            csv_anomalii = df_anomalii[display_cols].to_csv(index=False).encode('utf-8-sig')
            st.download_button(
                label="🚨 Descarcă Doar Anomalii (CSV)",
                data=csv_anomalii,
                file_name=f"analiza_voturi_{agregare.lower()}_anomalii.csv",
                mime="text/csv",
                help="Descarcă doar zonele cu suspiciune moderată sau ridicată"
            )
        else:
            st.info("Nicio anomalie detectată pentru export")

# ============================================================================
# ANALIZĂ TOP/BOTTOM
# ============================================================================

st.markdown("---")
st.markdown("## 🏆 Analiză Top/Bottom Zone")

tab1, tab2, tab3, tab4 = st.tabs(["🔝 Top Creșteri GS", "🔝 Top Creșteri ND", "📉 Top Scăderi", "🚨 Top Anomalii"])

with tab1:
    st.markdown("### 🔵 Top 20 Zone cu Cele Mai Mari Creșteri - George Simion")
    if 'Delta_GS' in df_filtered.columns:
        top_gs = df_filtered.nlargest(20, 'Delta_GS')[display_cols]
        st.dataframe(top_gs, use_container_width=True, height=400)
        
        fig_top_gs = px.bar(
            top_gs,
            x=top_gs[group_cols].astype(str).agg(' - '.join, axis=1),
            y='Delta_GS',
            title="Top 20 Creșteri Absolute GS",
            labels={'x': agregare, 'y': 'Delta Voturi'},
            color='Delta_GS',
            color_continuous_scale='Blues'
        )
        fig_top_gs.update_xaxes(showticklabels=False)
        st.plotly_chart(fig_top_gs, use_container_width=True)

with tab2:
    st.markdown("### 🔴 Top 20 Zone cu Cele Mai Mari Creșteri - Nicușor Dan")
    if 'Delta_ND' in df_filtered.columns:
        top_nd = df_filtered.nlargest(20, 'Delta_ND')[display_cols]
        st.dataframe(top_nd, use_container_width=True, height=400)
        
        fig_top_nd = px.bar(
            top_nd,
            x=top_nd[group_cols].astype(str).agg(' - '.join, axis=1),
            y='Delta_ND',
            title="Top 20 Creșteri Absolute ND",
            labels={'x': agregare, 'y': 'Delta Voturi'},
            color='Delta_ND',
            color_continuous_scale='Reds'
        )
        fig_top_nd.update_xaxes(showticklabels=False)
        st.plotly_chart(fig_top_nd, use_container_width=True)

with tab3:
    st.markdown("### 📉 Top 20 Zone cu Cele Mai Mari Scăderi")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 🔵 Scăderi GS")
        if 'Delta_GS' in df_filtered.columns:
            bottom_gs = df_filtered.nsmallest(20, 'Delta_GS')[display_cols]
            st.dataframe(bottom_gs, use_container_width=True, height=300)
    
    with col2:
        st.markdown("#### 🔴 Scăderi ND")
        if 'Delta_ND' in df_filtered.columns:
            bottom_nd = df_filtered.nsmallest(20, 'Delta_ND')[display_cols]
            st.dataframe(bottom_nd, use_container_width=True, height=300)

with tab4:
    st.markdown("### 🚨 Top 30 Zone cu Cele Mai Mari Scoruri de Anomalie")
    if 'Scor_Anomalie_Total' in df_filtered.columns:
        top_anomalii = df_filtered.nlargest(30, 'Scor_Anomalie_Total')[display_cols]
        st.dataframe(top_anomalii, use_container_width=True, height=400)
        
        if 'Delta_GS' in top_anomalii.columns and 'Delta_ND' in top_anomalii.columns:
            fig_anomalii = px.scatter(
                top_anomalii,
                x='Delta_GS',
                y='Delta_ND',
                size='Scor_Anomalie_Total',
                color='Scor_Anomalie_Total',
                hover_data=group_cols,
                title="Zone cu Scoruri Mari de Anomalie",
                labels={'Delta_GS': 'Delta GS', 'Delta_ND': 'Delta ND'},
                color_continuous_scale='YlOrRd'
            )
            fig_anomalii.add_hline(y=0, line_dash="dash", opacity=0.3)
            fig_anomalii.add_vline(x=0, line_dash="dash", opacity=0.3)
            st.plotly_chart(fig_anomalii, use_container_width=True)
    else:
        st.info("Scorul de anomalie nu este disponibil pentru datele filtrate")

# ============================================================================
# ANALIZĂ PE JUDEȚE
# ============================================================================

st.markdown("---")
st.markdown("## 🗺️ Analiză pe Județe")

df_judete = df.groupby('Județ').agg({
    'cod_secție': 'count',
    'GS_voturi_t1': 'sum',
    'GS_voturi_t2': 'sum',
    'ND_voturi_t1': 'sum',
    'ND_voturi_t2': 'sum',
    'prezenta_t1': 'sum',
    'prezenta_t2': 'sum',
    'Delta_GS': 'sum',
    'Delta_ND': 'sum',
    'Scor_Anomalie_Total': 'mean'
}).reset_index()

df_judete.columns = ['Județ', 'Nr_Secții', 'GS_T1', 'GS_T2', 'ND_T1', 'ND_T2', 
                     'Prezenta_T1', 'Prezenta_T2', 'Delta_GS', 'Delta_ND', 'Scor_Anomalie_Mediu']

df_judete['Ratio_GS'] = df_judete['GS_T2'] / df_judete['GS_T1'].replace(0, np.nan)
df_judete['Ratio_ND'] = df_judete['ND_T2'] / df_judete['ND_T1'].replace(0, np.nan)
df_judete['Delta_Prezenta'] = df_judete['Prezenta_T2'] - df_judete['Prezenta_T1']
df_judete['Pct_GS_T2'] = df_judete['GS_T2'] / (df_judete['GS_T2'] + df_judete['ND_T2']) * 100
df_judete['Pct_ND_T2'] = df_judete['ND_T2'] / (df_judete['GS_T2'] + df_judete['ND_T2']) * 100

df_judete_sorted = df_judete.sort_values('Scor_Anomalie_Mediu', ascending=False)

st.markdown("### 📊 Situație pe Județe")
st.dataframe(df_judete_sorted, use_container_width=True, height=400)

col1, col2 = st.columns(2)

with col1:
    fig_jud1 = px.bar(
        df_judete_sorted.head(20),
        x='Județ',
        y=['Delta_GS', 'Delta_ND'],
        title="Top 20 Județe - Delta Voturi",
        labels={'value': 'Delta Voturi', 'variable': 'Candidat'},
        barmode='group',
        color_discrete_map={'Delta_GS': 'blue', 'Delta_ND': 'red'}
    )
    fig_jud1.update_xaxes(tickangle=-45)
    st.plotly_chart(fig_jud1, use_container_width=True)

with col2:
    fig_jud2 = px.scatter(
        df_judete,
        x='Pct_GS_T2',
        y='Scor_Anomalie_Mediu',
        size='Nr_Secții',
        hover_data=['Județ', 'Delta_GS', 'Delta_ND'],
        title="Procent GS vs Scor Anomalie",
        labels={'Pct_GS_T2': '% Voturi GS (T2)', 'Scor_Anomalie_Mediu': 'Scor Anomalie Mediu'},
        color='Scor_Anomalie_Mediu',
        color_continuous_scale='Reds'
    )
    st.plotly_chart(fig_jud2, use_container_width=True)

# ============================================================================
# RAPORT SUMAR EXECUTIV
# ============================================================================

st.markdown("---")
st.markdown("## 📄 Raport Sumar Executiv")

with st.expander("📋 Generează Raport Complet", expanded=False):
    st.markdown(f"""
    ### 🗳️ RAPORT ANALIZĂ ELECTORALĂ - PREZIDENȚIALE 2025
    
    ---
    
    #### 📊 DATE GENERALE
    
    - **Total secții analizate**: {len(df):,}
    - **Total alegători Tur 1**: {total_voters_t1:,.0f}
    - **Total alegători Tur 2**: {total_voters_t2:,.0f}
    - **Diferență prezență**: {delta_voters:,.0f} ({(delta_voters/total_voters_t1*100):+.2f}%)
    
    ---
    
    #### 🔵 GEORGE-NICOLAE SIMION
    
    **Turul 1**: {total_gs_t1:,.0f} voturi  
    **Turul 2**: {total_gs_t2:,.0f} voturi  
    **Diferență**: {delta_gs:,.0f} voturi ({pct_gs:+.2f}%)  
    **Procent în T2**: {(total_gs_t2/(total_gs_t2+total_nd_t2)*100):.2f}%
    
    **Secții cu creștere din 0 voturi**: {sectii_crestere_0_gs:,}  
    **Raport median de creștere**: {df['Ratio_GS'].median():.2f}x
    
    ---
    
    #### 🔴 NICUȘOR-DANIEL DAN
    
    **Turul 1**: {total_nd_t1:,.0f} voturi  
    **Turul 2**: {total_nd_t2:,.0f} voturi  
    **Diferență**: {delta_nd:,.0f} voturi ({pct_nd:+.2f}%)  
    **Procent în T2**: {(total_nd_t2/(total_gs_t2+total_nd_t2)*100):.2f}%
    
    **Secții cu creștere din 0 voturi**: {sectii_crestere_0_nd:,}  
    **Raport median de creștere**: {df['Ratio_ND'].median():.2f}x
    
    ---
    
    #### 🚨 DETECTARE ANOMALII
    
    - **Secții normale**: {normal_count:,} ({normal_pct:.1f}%)
    - **Suspiciune ușoară**: {low_count:,} ({low_pct:.1f}%)
    - **Suspiciune moderată**: {med_count:,} ({med_pct:.1f}%)
    - **Suspiciune ridicată**: {high_count:,} ({high_pct:.1f}%)
    
    **Parametri detectare**:
    - Contamination (Isolation Forest): {threshold_label}
    - Prag Z-score: ±{z_threshold}
    
    ---
    
    #### 📋 INDICATORI CALITATE VOT
    
    - **Voturi nule medii**: {avg_null_votes:.2f}%
    - **Liste suplimentare medii**: {suppl_label}
    - **Mobilizare electorală medie**: {df['Mobilizare_Electorala'].mean():,.0f} alegători/secție
    
    ---
    
    #### 🏆 TOP 5 JUDEȚE - CREȘTERE GS
    
    | Județ | Delta GS | Ratio GS |
    |-------|----------|----------|
    """)
    
    top_5_gs = df_judete.nlargest(5, 'Delta_GS')[['Județ', 'Delta_GS', 'Ratio_GS']]
    for _, row in top_5_gs.iterrows():
        st.markdown(f"| {row['Județ']} | {row['Delta_GS']:,.0f} | {row['Ratio_GS']:.2f} |")
    
    st.markdown("""
    ---
    
    #### 🏆 TOP 5 JUDEȚE - CREȘTERE ND
    
    | Județ | Delta ND | Ratio ND |
    |-------|----------|----------|
    """)
    
    top_5_nd = df_judete.nlargest(5, 'Delta_ND')[['Județ', 'Delta_ND', 'Ratio_ND']]
    for _, row in top_5_nd.iterrows():
        st.markdown(f"| {row['Județ']} | {row['Delta_ND']:,.0f} | {row['Ratio_ND']:.2f} |")
    
    st.markdown("""
    ---
    
    #### 🚨 TOP 5 JUDEȚE - SCOR ANOMALIE
    
    | Județ | Nr. Secții | Scor Anomalie Mediu |
    |-------|------------|---------------------|
    """)
    
    top_5_anom = df_judete.nlargest(5, 'Scor_Anomalie_Mediu')[['Județ', 'Nr_Secții', 'Scor_Anomalie_Mediu']]
    for _, row in top_5_anom.iterrows():
        st.markdown(f"| {row['Județ']} | {row['Nr_Secții']:,} | {row['Scor_Anomalie_Mediu']:.2f} |")
    
    st.markdown(f"""
    ---
    
    #### 💡 OBSERVAȚII CHEIE
    
    1. **Context electoral**: Turul 1 a avut multipli candidați, voturile fiind distribuite pe un spectru larg. 
       Turul 2 a concentrat voturile pe doi finaliști, explicând creșterile semnificative.
    
    2. **Mobilizare**: O diferență de {delta_voters:,.0f} alegători între tururi indică 
       {'o mobilizare crescută' if delta_voters > 0 else 'o scădere a participării'}.
    
    3. **Anomalii**: {high_count + med_count:,} secții ({(high_count + med_count)/len(df)*100:.1f}%) 
       prezintă pattern-uri statistice neobișnuite care merită investigare detaliată.
    
    4. **Acoperire**: {coverage}. Scorul statistic nu dovedește o fraudă.
    
    ---
    
    #### ⚠️ RECOMANDĂRI
    
    - Verificare manuală a secțiilor cu suspiciune ridicată
    - Analiză detaliată a secțiilor cu creștere din 0 voturi
    - Investigare cazuri cu voturi nule peste {avg_null_votes + 2*df['Voturi_nule_pct'].std():.1f}%
    - {suppl_note}
    
    ---
    
    **Data raport**: {pd.Timestamp.now().strftime('%d.%m.%Y %H:%M')}  
    **Metodologie**: Isolation Forest + Z-score Analysis  
    **Sursă date**: fișiere CSV încărcate de utilizator
    """)
    
    # Generare raport text pentru download
    raport_text = f"""
╔══════════════════════════════════════════════════════════════════════════╗
║           RAPORT ANALIZĂ ELECTORALĂ - PREZIDENȚIALE 2025                ║
╚══════════════════════════════════════════════════════════════════════════╝

Data generare: {pd.Timestamp.now().strftime('%d.%m.%Y %H:%M')}

═══════════════════════════════════════════════════════════════════════════
                            DATE GENERALE
═══════════════════════════════════════════════════════════════════════════

Total secții analizate: {len(df):,}
Total alegători Tur 1: {total_voters_t1:,.0f}
Total alegători Tur 2: {total_voters_t2:,.0f}
Diferență prezență: {delta_voters:,.0f} ({(delta_voters/total_voters_t1*100):+.2f}%)

═══════════════════════════════════════════════════════════════════════════
                        GEORGE-NICOLAE SIMION
═══════════════════════════════════════════════════════════════════════════

Turul 1: {total_gs_t1:,.0f} voturi
Turul 2: {total_gs_t2:,.0f} voturi
Diferență: {delta_gs:,.0f} voturi ({pct_gs:+.2f}%)
Procent în T2: {(total_gs_t2/(total_gs_t2+total_nd_t2)*100):.2f}%

Secții cu creștere din 0 voturi: {sectii_crestere_0_gs:,}
Raport median de creștere: {df['Ratio_GS'].median():.2f}x

═══════════════════════════════════════════════════════════════════════════
                         NICUȘOR-DANIEL DAN
═══════════════════════════════════════════════════════════════════════════

Turul 1: {total_nd_t1:,.0f} voturi
Turul 2: {total_nd_t2:,.0f} voturi
Diferență: {delta_nd:,.0f} voturi ({pct_nd:+.2f}%)
Procent în T2: {(total_nd_t2/(total_gs_t2+total_nd_t2)*100):.2f}%

Secții cu creștere din 0 voturi: {sectii_crestere_0_nd:,}
Raport median de creștere: {df['Ratio_ND'].median():.2f}x

═══════════════════════════════════════════════════════════════════════════
                         DETECTARE ANOMALII
═══════════════════════════════════════════════════════════════════════════

Secții normale: {normal_count:,} ({normal_pct:.1f}%)
Suspiciune ușoară: {low_count:,} ({low_pct:.1f}%)
Suspiciune moderată: {med_count:,} ({med_pct:.1f}%)
Suspiciune ridicată: {high_count:,} ({high_pct:.1f}%)

Parametri detectare:
- Contamination (Isolation Forest): {threshold_label}
- Prag Z-score: ±{z_threshold}

═══════════════════════════════════════════════════════════════════════════
                      INDICATORI CALITATE VOT
═══════════════════════════════════════════════════════════════════════════

Voturi nule medii: {avg_null_votes:.2f}%
Liste suplimentare medii: {suppl_label}
Mobilizare electorală medie: {df['Mobilizare_Electorala'].mean():,.0f} alegători/secție

═══════════════════════════════════════════════════════════════════════════
                         TOP 5 JUDEȚE - GS
═══════════════════════════════════════════════════════════════════════════
"""
    
    for idx, row in top_5_gs.iterrows():
        raport_text += f"{row['Județ']}: {row['Delta_GS']:,.0f} voturi (ratio: {row['Ratio_GS']:.2f})\n"
    
    raport_text += f"""
═══════════════════════════════════════════════════════════════════════════
                         TOP 5 JUDEȚE - ND
═══════════════════════════════════════════════════════════════════════════
"""
    
    for idx, row in top_5_nd.iterrows():
        raport_text += f"{row['Județ']}: {row['Delta_ND']:,.0f} voturi (ratio: {row['Ratio_ND']:.2f})\n"
    
    raport_text += f"""
═══════════════════════════════════════════════════════════════════════════
                    TOP 5 JUDEȚE - SCOR ANOMALIE
═══════════════════════════════════════════════════════════════════════════
"""
    
    for idx, row in top_5_anom.iterrows():
        raport_text += f"{row['Județ']}: {row['Scor_Anomalie_Mediu']:.2f} (secții: {row['Nr_Secții']:,})\n"
    
    raport_text += f"""
═══════════════════════════════════════════════════════════════════════════
                          OBSERVAȚII CHEIE
═══════════════════════════════════════════════════════════════════════════

1. Context electoral: Turul 1 a avut multipli candidați, voturile fiind 
   distribuite pe un spectru larg. Turul 2 a concentrat voturile pe doi 
   finaliști, explicând creșterile semnificative.

2. Mobilizare: O diferență de {delta_voters:,.0f} alegători între tururi 
   indică {'o mobilizare crescută' if delta_voters > 0 else 'o scădere a participării'}.

3. Anomalii: {high_count + med_count:,} secții ({(high_count + med_count)/len(df)*100:.1f}%) 
   prezintă pattern-uri statistice neobișnuite care merită investigare 
   detaliată.

4. Acoperire: {coverage}. Scorul statistic nu dovedește o fraudă.

═══════════════════════════════════════════════════════════════════════════
                           RECOMANDĂRI
═══════════════════════════════════════════════════════════════════════════

✓ Verificare manuală a secțiilor cu suspiciune ridicată
✓ Analiză detaliată a secțiilor cu creștere din 0 voturi
✓ Investigare cazuri cu voturi nule peste {avg_null_votes + 2*df['Voturi_nule_pct'].std():.1f}%
✓ {suppl_note}

═══════════════════════════════════════════════════════════════════════════

Metodologie: Isolation Forest + Z-score Analysis
Sursă date: fișiere CSV încărcate de utilizator

═══════════════════════════════════════════════════════════════════════════
                      FIN RAPORT
═══════════════════════════════════════════════════════════════════════════
"""
    
    st.download_button(
        label="📥 Descarcă Raport Text Complet",
        data=raport_text.encode('utf-8-sig'),
        file_name=f"raport_electoral_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.txt",
        mime="text/plain"
    )

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem;">
    <p><strong>🗳️ Analiză Voturi Prezidențiale 2025</strong></p>
    <p>Aplicație dezvoltată pentru analiză statistică și detectare anomalii electorale</p>
    <p>Sursă date: <a href="https://prezenta.roaep.ro" target="_blank">Autoritatea Electorală Permanentă</a></p>
    <p style="font-size: 0.9rem; margin-top: 1rem;">
        ⚠️ Această aplicație este un instrument de analiză statistică. 
        Anomaliile detectate necesită verificare și interpretare în context.
    </p>
    <p style="font-size: 0.8rem; color: #999; margin-top: 1rem;">
        Metodologie: Isolation Forest + Z-score Analysis | 
        Versiune: 2.1 (Corectată) | 
        Ultima actualizare: Octombrie 2025
    </p>
</div>
""", unsafe_allow_html=True)
