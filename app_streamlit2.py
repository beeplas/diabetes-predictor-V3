"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  app_standalone2.py  —  Standalone Streamlit App                             ║
║                                                                              ║
║  Loads patients_full_package.pkl directly (no API needed).                      ║
║             It contains two models KNN and Gradient boosting                                                                  ║
║  Usage:                                                                      ║
║    pip install streamlit pandas numpy scikit-learn joblib plotly             ║
║    streamlit run app_standalone2.py                                           ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib, json, os, time
import plotly.graph_objects as go



# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Patient Risk Predictor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)
page = st.sidebar.radio("Navigation", ["Predict", "About"])
# ─── CSS ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.stApp{background:linear-gradient(135deg,#0f172a 0%,#1e293b 60%,#0f172a 100%);color:#e2e8f0;}
header[data-testid="stHeader"]{background:transparent;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#1e293b,#0f172a);border-right:1px solid #334155;}
[data-testid="stSidebar"] *{color:#cbd5e1;}
.hero{text-align:center;padding:36px 0 22px;}
.hero h1{font-size:2.5rem;font-weight:700;background:linear-gradient(90deg,#38bdf8,#818cf8,#f472b6);
         -webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:6px;}
.hero p{color:#94a3b8;font-size:1rem;margin:0;}
.card{background:rgba(30,41,59,0.85);border:1px solid #334155;border-radius:16px;
      padding:22px;margin-bottom:14px;box-shadow:0 4px 20px rgba(0,0,0,0.4);}
.stitle{font-size:.78rem;font-weight:600;color:#38bdf8;text-transform:uppercase;
        letter-spacing:.08em;margin-bottom:10px;}
.res-high{background:linear-gradient(135deg,rgba(239,68,68,.15),rgba(239,68,68,.05));
          border:2px solid #ef4444;border-radius:14px;padding:24px;text-align:center;}
.res-low{background:linear-gradient(135deg,rgba(34,197,94,.15),rgba(34,197,94,.05));
         border:2px solid #22c55e;border-radius:14px;padding:24px;text-align:center;}
.rtitle{font-size:1.85rem;font-weight:700;margin-bottom:4px;}
.rsub{color:#94a3b8;font-size:.88rem;}
.stButton>button{background:linear-gradient(135deg,#38bdf8,#818cf8);color:white;
                 border:none;border-radius:12px;padding:13px 32px;font-size:1rem;
                 font-weight:600;width:100%;transition:all .3s;}
.stButton>button:hover{transform:translateY(-2px);box-shadow:0 8px 20px rgba(56,189,248,.4);}
</style>
""", unsafe_allow_html=True)

# ─── Load artefacts ───────────────────────────────────────────────────────────
@st.cache_resource
def load_artefacts():
    model_path = "patients_full_package.pkl"
    
    if not os.path.exists(model_path):
        return None 
    
    # 1. Load the entire bundle (dictionary)
    return joblib.load(model_path)
bundle = load_artefacts()
available_models = [k for k in bundle.keys() if k != "feature_columns"]
selected_model_key = st.sidebar.selectbox("Select Model", available_models)
    # 2. Extract the "winner" model and feature list from the dictionary
if bundle:
    
    model = bundle[selected_model_key] 
    FEATURE_COLS = bundle["feature_columns"] 
    
    
    algo_name = model.steps[-1][1].__class__.__name__

else:
    
    st.error("Model package not found.")
    model = None

# ─── Feature UI metadata ──────────────────────────────────────────────────────
# Only the 8 core sliders; engineered / encoded features are computed below.
SLIDERS = {
    "pregnancies"               :{"min":0,   "max":20,  "default":3,    "step":1,    "unit":"count",  "icon":"🤰"},
    "glucose"                   :{"min":44,  "max":300, "default":120,  "step":1,    "unit":"mg/dL",  "icon":"🍬"},
    "blood_pressure"            :{"min":20,  "max":130, "default":72,   "step":1,    "unit":"mm Hg",  "icon":"💓"},
    "skin_thickness"            :{"min":7,   "max":100, "default":23,   "step":1,    "unit":"mm",     "icon":"📏"},
    "insulin"                   :{"min":14,  "max":900, "default":79,   "step":1,    "unit":"µU/mL",  "icon":"💉"},
    "bmi"                       :{"min":15., "max":70., "default":32.,  "step":.1,   "unit":"kg/m²",  "icon":"⚖️"},
    "diabetes_pedigree_function":{"min":.05, "max":2.5, "default":.47,  "step":.001, "unit":"score",  "icon":"🧬"},
    "age"                       :{"min":21,  "max":90,  "default":35,   "step":1,    "unit":"years",  "icon":"🎂"},
}

BMI_CATS    = ['Underweight','Normal','Overweight','Obese']
BLOOD_TYPES = ['A','B','AB','O']

# ─── Helper: build the full feature row ──────────────────────────────────────
def build_row(inputs: dict, bmi_cat: str, blood_type: str) -> pd.DataFrame:
    """
    Reconstructs the full feature vector the pipeline expects.
    Mirrors the encoding done in the notebook (Step 5).
    """
    bmi_cat_enc = BMI_CATS.index(bmi_cat)          # ordinal 0-3

    # One-hot for blood type (drop_first=True dropped 'A')
    blood_B  = int(blood_type == 'B')
    blood_AB = int(blood_type == 'AB')
    blood_O  = int(blood_type == 'O')

    ins_gluc_ratio = inputs["insulin"] / (inputs["glucose"] + 1)

    row = {**inputs,
           "bmi_category_enc"      : bmi_cat_enc,
           "insulin_glucose_ratio" : ins_gluc_ratio,
           "blood_B"               : blood_B,
           "blood_AB"              : blood_AB,
           "blood_O"               : blood_O}

    # Keep only the columns the model knows, in the right order
    if FEATURE_COLS:
        row = {k: row.get(k, 0) for k in FEATURE_COLS}

    return pd.DataFrame([row])

# ─── Plotly helpers ───────────────────────────────────────────────────────────
def gauge(p: float) -> go.Figure:
    pct   = p * 100
    color = "#22c55e" if pct < 30 else ("#f59e0b" if pct < 60 else "#ef4444")
    fig   = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pct,
        number={"suffix":"%","font":{"size":34,"color":"#e2e8f0"}},
        gauge={"axis":{"range":[0,100],"tickfont":{"color":"#94a3b8"}},
               "bar":{"color":color,"thickness":.28},
               "bgcolor":"#1e293b","borderwidth":0,
               "steps":[{"range":[0,30],"color":"rgba(34,197,94,.07)"},
                        {"range":[30,60],"color":"rgba(245,158,11,.07)"},
                        {"range":[60,100],"color":"rgba(239,68,68,.07)"}],
               "threshold":{"line":{"color":"#f8fafc","width":3},
                             "thickness":.75,"value":50}},
        title={"text":"Diabetes Probability","font":{"color":"#94a3b8","size":13}},
    ))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                      height=250,margin=dict(t=40,b=10,l=20,r=20))
    return fig

def proba_bar(p0: float, p1: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(y=[""],x=[p0*100],orientation="h",name="No Diabetes",
                         marker_color="#3b82f6",text=f"{p0:.1%}",textposition="auto"))
    fig.add_trace(go.Bar(y=[""],x=[p1*100],orientation="h",name="Diabetes",
                         marker_color="#ef4444",text=f"{p1:.1%}",textposition="auto"))
    fig.update_layout(barmode="stack",paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)",
                      font={"color":"#94a3b8","family":"Inter"},
                      legend={"font":{"color":"#94a3b8"},"orientation":"h","y":-0.5},
                      xaxis={"range":[0,100],"color":"#475569"},
                      yaxis={"visible":False},
                      height=120,margin=dict(t=10,b=50,l=0,r=0))
    return fig

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:16px 0 8px;'>
        <span style='font-size:2.2rem'>🩺</span>
        <h2 style='color:#38bdf8;margin:6px 0 2px;font-size:1.1rem;'>Patient Risk Predictor</h2>
        <p style='color:#64748b;font-size:.75rem;margin:0;'>Standalone — model loaded locally</p>
    </div><hr style='border-color:#334155;margin:12px 0;'/>
    """, unsafe_allow_html=True)

    if model:
        st.sidebar.markdown(f"""
    <div style='background:rgba(56,189,248,.08);border:1px solid #38bdf8;
                border-radius:10px;padding:10px 14px;margin-bottom:14px;'>
        <p style='margin:0;font-size:.75rem;color:#64748b;'>Active model</p>
        <p style='margin:0;font-size:.9rem;color:#38bdf8;font-weight:600;'>{selected_model_key} ({algo_name})</p>
    </div>
    """, unsafe_allow_html=True)
    else:
    # Updated the error message to match your new bundle filename
        st.sidebar.error("patients_full_package.pkl not found.\nRun the notebook first.")

        page = st.radio("", ["🏠 Predict","📊 Batch","ℹ️ About"],
                    label_visibility="collapsed")

        st.markdown("""<hr style='border-color:#334155;margin:16px 0;'/>
    <div style='font-size:.72rem;color:#475569;text-align:center;line-height:1.9;'>
    For educational use only.<br>Not a medical device.
    </div>""", unsafe_allow_html=True)

# ─── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class='hero'>
    <h1>🩺 Patient Diabetes Risk Predictor</h1>
    <p>Standalone app — ML pipeline loaded directly from disk</p>
</div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
# PAGE: PREDICT
# ═══════════════════════════════════════════════════════════════════════
if "Predict" in page:
    if not model:
        st.error("Model not found. Run the notebook first.")
        st.stop()

    st.markdown("<div class='stitle'>Patient Measurements</div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    inputs = {}
    feats_list = list(SLIDERS.items())

    for idx, (feat, meta) in enumerate(feats_list):
        c = col1 if idx < 4 else col2
        with c:
            st.markdown(f"""
            <div style='display:flex;align-items:center;gap:7px;margin:8px 0 2px;'>
                <span style='font-size:1.1rem;'>{meta['icon']}</span>
                <span style='font-weight:600;color:#e2e8f0;'>{feat.replace('_',' ').title()}</span>
                <span style='font-size:.75rem;color:#64748b;'>({meta['unit']})</span>
            </div>""", unsafe_allow_html=True)
            kw = dict(min_value=meta["min"], max_value=meta["max"],
                      value=meta["default"], step=meta["step"],
                      label_visibility="collapsed", key=f"sl_{feat}")
            inputs[feat] = st.slider(feat, **kw)

    st.markdown("<div class='stitle' style='margin-top:18px;'>Categorical Inputs</div>",
                unsafe_allow_html=True)
    cc1, cc2 = st.columns(2)
    with cc1:
        st.markdown("<span style='color:#e2e8f0;font-weight:600;'>BMI Category (Ordinal)</span>",
                    unsafe_allow_html=True)
        # Auto-derive from BMI value
        bmi_val = inputs["bmi"]
        if bmi_val < 18.5:    auto_cat = "Underweight"
        elif bmi_val < 25:    auto_cat = "Normal"
        elif bmi_val < 30:    auto_cat = "Overweight"
        else:                 auto_cat = "Obese"
        bmi_cat = st.selectbox("BMI Category", BMI_CATS,
                               index=BMI_CATS.index(auto_cat),
                               label_visibility="collapsed", key="bmi_cat")
    with cc2:
        st.markdown("<span style='color:#e2e8f0;font-weight:600;'>Blood Type (Nominal)</span>",
                    unsafe_allow_html=True)
        blood_type = st.selectbox("Blood Type", BLOOD_TYPES,
                                  label_visibility="collapsed", key="bt")

    st.markdown("<br>", unsafe_allow_html=True)
    btn = st.columns([1,2,1])[1]
    with btn:
        clicked = st.button("⚡ Analyse Risk", use_container_width=True)

    if clicked:
        with st.spinner("Running model..."):
            time.sleep(0.3)
            row        = build_row(inputs, bmi_cat, blood_type)
            pred_class = int(model.predict(row)[0])
            proba      = model.predict_proba(row)[0]
            p0, p1     = float(proba[0]), float(proba[1])

        st.markdown("---")
        if pred_class == 1:
            st.markdown(f"""
            <div class='res-high'>
                <div class='rtitle' style='color:#ef4444;'>🔴 Elevated Diabetes Risk</div>
                <div class='rsub'>Probability: <strong style='color:#ef4444;'>{p1:.1%}</strong>
                &nbsp;|&nbsp; Risk level: <strong style='color:#ef4444;'>
                {'High' if p1>=.6 else 'Moderate'}</strong></div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class='res-low'>
                <div class='rtitle' style='color:#22c55e;'>🟢 Low Diabetes Risk</div>
                <div class='rsub'>Probability of no diabetes: <strong style='color:#22c55e;'>
                {p0:.1%}</strong> &nbsp;|&nbsp; Risk level: <strong style='color:#22c55e;'>
                Low</strong></div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        m1,m2,m3 = st.columns(3)
        m1.metric("P(No Diabetes)", f"{p0:.1%}")
        m2.metric("P(Diabetes)",    f"{p1:.1%}")
        m3.metric("Prediction",     "DM" if pred_class else "No DM")

        c1,c2 = st.columns(2)
        with c1:
            st.markdown("<div class='stitle'>Risk Gauge</div>", unsafe_allow_html=True)
            st.plotly_chart(gauge(p1), use_container_width=True,
                            config={"displayModeBar":False})
        with c2:
            st.markdown("<div class='stitle'>Class Probabilities</div>",
                        unsafe_allow_html=True)
            st.plotly_chart(proba_bar(p0, p1), use_container_width=True,
                            config={"displayModeBar":False})

        st.markdown("""
        <div style='margin-top:20px;padding:12px 18px;
                    background:rgba(245,158,11,.08);border:1px solid rgba(245,158,11,.3);
                    border-radius:10px;font-size:.8rem;color:#94a3b8;'>
            ⚠️ <strong style='color:#f59e0b;'>Disclaimer:</strong>
            Educational use only. Not a certified medical device.
        </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
# PAGE: BATCH
# ═══════════════════════════════════════════════════════════════════════
elif "Batch" in page:
    if not model:
        st.error("Model not found.")
        st.stop()

    st.markdown("<div class='stitle'>Batch Prediction — Upload CSV</div>",
                unsafe_allow_html=True)
    st.markdown("""
    <div class='card'>
        <p style='color:#94a3b8;'>Upload a CSV with these columns (others are ignored):<br><br>
        <code style='background:#0f172a;padding:4px 8px;border-radius:4px;color:#38bdf8;'>
        pregnancies, glucose, blood_pressure, skin_thickness, insulin,
        bmi, diabetes_pedigree_function, age, bmi_category, blood_type
        </code></p>
    </div>""", unsafe_allow_html=True)

    uploaded = st.file_uploader("", type=["csv"], label_visibility="collapsed")

    if uploaded:
        batch = pd.read_csv(uploaded)

        # Encode categoricals the same way as the notebook
        BMI_MAP = {v:i for i,v in enumerate(BMI_CATS)}
        batch['bmi_category_enc']       = batch['bmi_category'].map(BMI_MAP).fillna(2).astype(int)
        batch['insulin_glucose_ratio']  = batch['insulin'] / (batch['glucose'] + 1)
        batch['blood_B']  = (batch['blood_type'] == 'B' ).astype(int)
        batch['blood_AB'] = (batch['blood_type'] == 'AB').astype(int)
        batch['blood_O']  = (batch['blood_type'] == 'O' ).astype(int)

        if FEATURE_COLS:
            X_batch = batch[[c for c in FEATURE_COLS if c in batch.columns]]
            # Add any missing columns as 0
            for c in FEATURE_COLS:
                if c not in X_batch.columns:
                    X_batch[c] = 0
            X_batch = X_batch[FEATURE_COLS]
        else:
            num_cols = list(SLIDERS.keys()) + ['bmi_category_enc',
                        'insulin_glucose_ratio','blood_B','blood_AB','blood_O']
            X_batch = batch[[c for c in num_cols if c in batch.columns]]

        preds  = model.predict(X_batch)
        probas = model.predict_proba(X_batch)[:,1]

        batch['Prediction']   = preds
        batch['Diagnosis']    = np.where(preds==1,"Diabetes","No Diabetes")
        batch['P(Diabetes)%'] = (probas*100).round(1)
        batch['Risk']         = pd.cut(probas*100,[0,30,60,100],
                                       labels=["Low","Moderate","High"])

        n_dm = int((preds==1).sum())
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("Total",    len(batch))
        m2.metric("No DM",    len(batch)-n_dm)
        m3.metric("DM",       n_dm)
        m4.metric("DM rate",  f"{n_dm/len(batch)*100:.1f}%")

        st.dataframe(batch, use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download Results",
                           batch.to_csv(index=False).encode(),
                           "predictions.csv","text/csv")

# ═══════════════════════════════════════════════════════════════════════
# PAGE: ABOUT
# ═══════════════════════════════════════════════════════════════════════
elif "About" in page:
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
        <div class='card'>
            <div class='stitle'>Pipeline Steps</div>
            <ol style='color:#94a3b8;line-height:2.2;padding-left:18px;'>
                <li>Fetch from Neon PostgreSQL</li>
                <li>Save as CSV backup</li>
                <li>EDA: distributions, heatmap, box plots</li>
                <li>Fix impossible zeros → median imputation</li>
                <li>Fix NaN → median / mode imputation</li>
                <li>Detect outliers via Z-score</li>
                <li>OrdinalEncoder (BMI category)</li>
                <li>One-Hot Encoding (blood type)</li>
                <li>Engineer insulin/glucose ratio</li>
                <li>SMOTE on training set</li>
                <li>60/20/20 split</li>
                <li>Scaler comparison</li>
                <li>GridSearchCV — 5 algorithms</li>
                <li>Save patients_pipeline.pkl</li>
            </ol>
        </div>""", unsafe_allow_html=True)
    with col_b:
        st.markdown(f"""
        <div class='card'>
            <div class='stitle'>Loaded Model</div>
            <table style='color:#94a3b8;width:100%;border-collapse:collapse;'>
                <tr><td style='padding:6px 0;'>Algorithm</td>
                    <td style='color:#38bdf8;'>{algo_name or 'N/A'}</td></tr>
                <tr><td style='padding:6px 0;'>File</td>
                    <td style='color:#e2e8f0;'>patients_pipeline.pkl</td></tr>
                <tr><td style='padding:6px 0;'>Features</td>
                    <td style='color:#e2e8f0;'>{len(FEATURE_COLS) if FEATURE_COLS else '?'}</td></tr>
                <tr><td style='padding:6px 0;'>Source data</td>
                    <td style='color:#e2e8f0;'>Neon PostgreSQL</td></tr>
            </table>
        </div>
        <div class='card'>
            <div class='stitle'>Run This App</div>
            <pre style='color:#38bdf8;font-size:.82rem;'>
pip install streamlit pandas numpy \\
    scikit-learn joblib plotly
streamlit run app_standalone.py</pre>
        </div>""", unsafe_allow_html=True)
