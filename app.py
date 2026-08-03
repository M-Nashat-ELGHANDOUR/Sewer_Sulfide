import io
import warnings

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import streamlit as st
from tensorflow.keras.models import load_model
from sklearn.exceptions import InconsistentVersionWarning

warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

# =============================================================
# Page configuration
# =============================================================
st.set_page_config(
    page_title="Sewer Sulfide Prediction",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================
# Design tokens  (light + royal blue + warm orange)
# =============================================================
BG = "#F6F8FC"
INK = "#182338"
BLUE = "#2563EB"
BLUE_DEEP = "#1E3A8A"
ORANGE = "#F97316"
TEXT = "#182338"
MUTED = "#5B6B86"
GRID = "#E2E8F3"

ICON_DROP = (
    '<svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="#2563EB" '
    'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 2.5s6.5 7 6.5 11.5a6.5 6.5 0 0 1-13 0C5.5 9.5 12 2.5 12 2.5z"/></svg>'
)
ICON_LAYERS = (
    '<svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="#2563EB" '
    'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 2.5 2.5 7.5 12 12.5l9.5-5L12 2.5z"/><path d="M2.5 12 12 17l9.5-5"/>'
    '<path d="M2.5 16.5 12 21.5l9.5-5"/></svg>'
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');

html { font-size: 17.5px; }
html, body, [class*="css"], .stMarkdown, p, span, div, label, input {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
h1, h2, h3 { font-family: 'Fraunces', Georgia, serif !important; letter-spacing: -0.01em; color: #142033; }

.stApp { background:
  radial-gradient(80% 55% at 88% -8%, rgba(37,99,235,0.10) 0%, rgba(37,99,235,0) 55%),
  radial-gradient(70% 50% at 0% 0%, rgba(249,115,22,0.06) 0%, rgba(249,115,22,0) 50%),
  #F6F8FC; }
.block-container { padding-top: 2rem; max-width: 1160px; }

@keyframes rise { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
.rise { animation: rise .5s ease both; }
@media (prefers-reduced-motion: reduce) { .rise { animation: none; } }

.eyebrow {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.76rem;
  letter-spacing: 0.24em; text-transform: uppercase; color: #2563EB;
}

/* ---------- Hero ---------- */
.hero {
  position: relative; border: 1px solid #E1E8F5; border-radius: 20px; padding: 40px 42px;
  background: linear-gradient(150deg, #FFFFFF 0%, #F1F5FE 100%);
  box-shadow: 0 12px 30px rgba(37,99,235,0.08); margin-bottom: 28px; overflow: hidden;
}
.hero::before { content:''; position:absolute; top:0; left:0; right:0; height:4px;
  background: linear-gradient(90deg, #2563EB 0%, #6366F1 45%, #F97316 100%); }
.hero h1 { font-size: 3.2rem; line-height: 1.04; margin: 14px 0 16px 0; font-weight: 600; }
.hero p.lede { color: #45557A; font-size: 1.16rem; max-width: 60ch; margin: 0; line-height: 1.55; }
.hero .rule { height: 3px; width: 120px; margin-top: 22px; border-radius: 3px;
  background: linear-gradient(90deg, #2563EB, #F97316); }

/* ---------- Choice cards ---------- */
.choice {
  position: relative; border: 1px solid #E1E8F5; border-radius: 18px;
  padding: 28px 28px 24px 28px; height: 100%; overflow: hidden; background: #FFFFFF;
  box-shadow: 0 8px 22px rgba(24,35,56,0.06);
  transition: border-color .18s ease, box-shadow .18s ease, transform .18s ease;
}
.choice::before { content:''; position:absolute; top:0; left:0; right:0; height:3px;
  background: linear-gradient(90deg, #2563EB, rgba(37,99,235,0)); }
.choice:hover { transform: translateY(-3px); border-color: #2563EB;
  box-shadow: 0 18px 40px rgba(37,99,235,0.16); }
.choice .badge {
  width: 54px; height: 54px; border-radius: 15px; display:flex; align-items:center; justify-content:center;
  background: linear-gradient(150deg, #EAF1FF, #DCE8FF); border: 1px solid #CFE0FF; margin-bottom: 18px;
}
.choice .tag {
  display:inline-block; font-family:'IBM Plex Mono', monospace; font-size:0.72rem;
  letter-spacing:0.16em; text-transform:uppercase; color:#2563EB;
  background: #EAF1FF; padding: 3px 11px; border-radius: 999px; margin-bottom: 12px;
}
.choice h3 { font-size: 1.75rem; margin: 0 0 10px 0; color:#142033 !important; font-weight:600; }
.choice .params { font-family:'IBM Plex Mono', monospace; color:#EA6A0E; font-weight:600; font-size:0.92rem; letter-spacing:0.02em; }
.choice p { color:#51617F; font-size:1rem; margin:10px 0 0 0; line-height:1.55; }

/* ---------- Result readout (signature) ---------- */
.result {
  position: relative; border: 1px solid #FAD9BC; border-radius: 20px; padding: 36px 30px; text-align:center;
  background: radial-gradient(120% 130% at 50% 0%, rgba(249,115,22,0.10) 0%, rgba(255,255,255,0) 55%), #FFFFFF;
  box-shadow: 0 16px 40px rgba(249,115,22,0.12);
}
.result::before { content:''; position:absolute; top:0; left:0; right:0; height:4px; border-radius:20px 20px 0 0;
  background: linear-gradient(90deg, #F97316, #FB923C); }
.result .rlabel {
  font-family:'IBM Plex Mono', monospace; font-size:0.82rem; letter-spacing:0.2em;
  text-transform:uppercase; color:#2563EB; margin-bottom:8px;
}
.result .value {
  font-family:'Fraunces', serif; font-weight:600; font-size:5.6rem; line-height:1; color:#1E3A8A;
}
.result .unit { font-family:'Inter',sans-serif; font-size:1.4rem; color:#5B6B86; font-weight:500; }
.result .sub { color:#5B6B86; font-size:1.02rem; margin-top:10px; }

/* ---------- Buttons ---------- */
.stButton > button {
  border-radius: 12px; border: 1px solid #C7D7F7; background:#FFFFFF; color:#1E3A8A;
  font-weight:600; font-size:1.02rem; padding:0.6rem 1.1rem; transition: all .16s ease;
}
.stButton > button:hover { background:#EAF1FF !important; border-color:#2563EB !important; color:#1E3A8A !important; }
.stButton > button[kind="primary"] {
  background:#F97316 !important; border:none !important; color:#FFFFFF !important;
  font-weight:700; font-size:1.1rem; padding:0.72rem 1.5rem; box-shadow:0 8px 22px rgba(249,115,22,0.3);
}
.stButton > button[kind="primary"]:hover { background:#EA6A0E !important; box-shadow:0 10px 26px rgba(249,115,22,0.42) !important; }

/* ---------- Inputs ---------- */
.stNumberInput label { font-size:1.02rem !important; font-weight:600 !important; color:#33425F !important; margin-bottom:4px; }
.stNumberInput div[data-baseweb="input"] { border:1px solid #C7D7F7 !important; border-radius:12px !important; }
.stNumberInput input { font-size:1.25rem !important; padding:0.55rem 0.7rem !important; color:#142033 !important; font-weight:600; }
.stNumberInput div[data-baseweb="input"]:focus-within { border-color:#2563EB !important; box-shadow:0 0 0 3px rgba(37,99,235,0.16) !important; }
.stFileUploader label { font-size:1.02rem !important; font-weight:600 !important; color:#33425F !important; }

/* ---------- Tabs ---------- */
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid #E1E8F5; }
.stTabs [data-baseweb="tab"] { font-size:1.03rem; font-weight:600; padding:8px 16px; color:#5B6B86; }
.stTabs [aria-selected="true"] { color:#2563EB !important; }
.stTabs [data-baseweb="tab-highlight"] { background:#2563EB !important; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] { background:#FFFFFF; border-right:1px solid #E1E8F5; }
section[data-testid="stSidebar"] * { font-size:1rem; }
.sb-title { font-family:'IBM Plex Mono', monospace; font-size:0.74rem; letter-spacing:0.2em;
  text-transform:uppercase; color:#2563EB; margin:2px 0 6px 0; }
.sb-item { color:#45557A; margin-bottom:12px; line-height:1.5; }
.sb-item b { color:#142033; }
.sb-div { height:1px; background:#E7EDF8; margin:16px 0; }
.sb-note { color:#67769A; font-size:0.92rem; line-height:1.5; }

h2 { font-size:2rem !important; }
.footnote { color:#7180A0; font-size:0.94rem; border-top:1px solid #E1E8F5; padding-top:16px; margin-top:32px; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

plt.rcParams.update({
    "font.size": 12,
    "text.color": MUTED,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})


# =============================================================
# Excel helpers
# =============================================================
def convert_df_to_excel(df):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
        df.to_excel(writer, index=False, sheet_name="Sheet1")
    return output.getvalue()


def get_template_excel(columns):
    return convert_df_to_excel(pd.DataFrame(columns=columns))


# =============================================================
# Model loading
# =============================================================
@st.cache_resource
def load_basic_models():
    try:
        scaler = joblib.load("scaler.pkl")
        gpr_model = joblib.load("gpr_model.pkl")
        catboost_model = joblib.load("catboost_model.pkl")
        mlp_model = joblib.load("mlp_model.pkl")
        tabnet_model = load_model("tabnet_model.keras")
        lstm_model = load_model("lstm_model.keras")
        return scaler, gpr_model, catboost_model, mlp_model, tabnet_model, lstm_model
    except Exception as e:
        print(f"Error loading basic models: {e}")
        return None


@st.cache_resource
def load_advanced_models():
    try:
        scaler = joblib.load("scaler_9inputs.pkl")
        gpr_model = joblib.load("gpr_model_9inputs.pkl")
        catboost_model = joblib.load("catboost_model_9inputs.pkl")
        mlp_model = joblib.load("mlp_model_9inputs.pkl")
        tabnet_model = load_model("tabnet_model_9inputs.keras")
        lstm_model = load_model("lstm_model_9inputs.keras")
        return scaler, gpr_model, catboost_model, mlp_model, tabnet_model, lstm_model
    except Exception as e:
        print(f"Error loading advanced models: {e}")
        return None


# =============================================================
# Prediction
# =============================================================
def predict_with_models(models, data_row):
    scaler, gpr_model, catboost_model, mlp_model, tabnet_model, lstm_model = models
    x = np.array(data_row).reshape(1, -1)
    x_scaled = scaler.transform(x)
    x_seq = x_scaled.reshape(1, 1, -1)

    def as_scalar(v):
        return float(np.array(v).ravel()[0])

    p_gpr = as_scalar(gpr_model.predict(x_scaled))
    p_cat = as_scalar(catboost_model.predict(x_scaled))
    p_mlp = as_scalar(mlp_model.predict(x_scaled))
    p_tab = as_scalar(tabnet_model.predict(x_seq, verbose=0))
    p_lstm = as_scalar(lstm_model.predict(x_seq, verbose=0))
    ensemble = (p_gpr + p_cat + p_mlp + p_tab + p_lstm) / 5.0
    return {"GPR": p_gpr, "CatBoost": p_cat, "MLP": p_mlp,
            "TabNet": p_tab, "LSTM": p_lstm, "Ensemble": ensemble}


# =============================================================
# UI pieces
# =============================================================
def render_result(preds, context_label):
    final = preds["Ensemble"]
    st.markdown(
        f"""
        <div class="result rise">
            <div class="rlabel">Final ensemble prediction · {context_label}</div>
            <div class="value">{final:.4f} <span class="unit">mg/L</span></div>
            <div class="sub">Dissolved sulfide (S<sup>2−</sup>) concentration</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("Model contribution")

    labels = ["GPR", "CatBoost", "MLP", "TabNet", "LSTM", "Ensemble"]
    values = [preds[k] for k in labels]
    colors = [BLUE] * 5 + [ORANGE]

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    bars = ax.bar(labels, values, color=colors, width=0.64)
    ax.set_ylabel("Concentration (mg/L)", fontsize=13, color=MUTED)
    ax.set_ylim(0, max(values) * 1.28 if max(values) > 0 else 1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=12, colors=MUTED)
    for i, bar in enumerate(bars):
        y = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, y, f"{y:.3f}",
                ha="center", va="bottom", fontsize=11,
                fontweight="bold" if i == 5 else "normal",
                color=ORANGE if i == 5 else MUTED)
    st.pyplot(fig)


def single_prediction_ui(models, columns, defaults, context_label):
    cols = st.columns(3)
    inputs = {}
    for i, name in enumerate(columns):
        with cols[i % 3]:
            if name == "pH":
                inputs[name] = st.number_input(name, min_value=1.0, max_value=14.0, value=float(defaults[name]))
            else:
                inputs[name] = st.number_input(f"{name} (mg/L)", min_value=0.0, value=float(defaults[name]))
    if st.button("Run prediction", type="primary"):
        with st.spinner("Running ensemble models..."):
            try:
                data_row = [inputs[c] for c in columns]
                preds = predict_with_models(models, data_row)
                st.markdown("---")
                render_result(preds, context_label)
            except Exception as e:
                st.error(f"Prediction failed: {e}")


def batch_prediction_ui(models, columns, template_name, results_name):
    st.write("Upload an Excel file with these columns: " + ", ".join(f"`{c}`" for c in columns))
    st.download_button("Download Excel template", data=get_template_excel(columns),
                       file_name=template_name,
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    uploaded = st.file_uploader("Upload Excel file", type=["xlsx"])
    if not uploaded:
        return
    try:
        df = pd.read_excel(uploaded)
    except Exception as e:
        st.error(f"Could not read the file: {e}")
        return
    missing = [c for c in columns if c not in df.columns]
    if missing:
        st.error("The file is missing required columns: " + ", ".join(missing))
        st.info("Download the template above to match the exact format.")
        return
    st.success(f"File accepted · {len(df)} rows ready.")
    if st.button("Run batch prediction", type="primary"):
        results = []
        progress = st.progress(0.0)
        for i, (_, row) in enumerate(df.iterrows()):
            results.append(predict_with_models(models, [row[c] for c in columns])["Ensemble"])
            progress.progress((i + 1) / len(df))
        out = df.copy()
        out["Predicted_Sulfide_mg_L"] = results
        st.dataframe(out, use_container_width=True)
        st.download_button("Download results", data=convert_df_to_excel(out),
                           file_name=results_name,
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def missing_models_notice(filenames):
    st.error("The model files for this mode were not found in the app folder.")
    st.markdown("Add the following files to the repository, then reload:")
    st.code("\n".join(filenames), language="text")


# =============================================================
# Columns / defaults
# =============================================================
BASIC_COLUMNS = ["BOD", "COD", "pH"]
BASIC_DEFAULTS = {"BOD": 154.0, "COD": 314.0, "pH": 6.5}
ADV_COLUMNS = ["BOD", "COD", "pH", "TSS", "NOx-N", "NH3-N", "TKN", "TP", "OP-P"]
ADV_DEFAULTS = {"BOD": 290.0, "COD": 480.0, "pH": 7.0, "TSS": 272.5, "NOx-N": 0.9,
                "NH3-N": 24.6, "TKN": 39.4, "TP": 5.24, "OP-P": 2.08}

# =============================================================
# Navigation
# =============================================================
if "page" not in st.session_state:
    st.session_state.page = "home"

def go_to(page):
    st.session_state.page = page
    st.rerun()

# =============================================================
# Sidebar
# =============================================================
with st.sidebar:
    st.markdown('<div class="sb-title">Model guide</div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-item"><b>Basic</b> — 3 parameters (BOD, COD, pH). A quick estimate when data is limited.</div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-item"><b>Advanced</b> — 9 parameters (adds TSS, NOx-N, NH3-N, TKN, TP, OP-P). Higher accuracy for complex profiles.</div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-div"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-title">Input modes</div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-item"><b>Single value</b> — enter parameters for one sample.</div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-item"><b>Batch (Excel)</b> — upload a sheet to process many samples at once.</div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-div"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-note">Each prediction averages five models: GPR, CatBoost, MLP, TabNet, and LSTM.</div>', unsafe_allow_html=True)

# =============================================================
# Home
# =============================================================
if st.session_state.page == "home":
    st.markdown(
        """
        <div class="hero rise">
          <div class="eyebrow">Wastewater · H₂S risk</div>
          <h1>Sewer Sulfide Prediction</h1>
          <p class="lede">Estimate dissolved sulfide concentration in sewer wastewater from routine
          quality parameters, using an ensemble of five machine learning models.</p>
          <div class="rule"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class="choice rise">
              <div class="badge">{ICON_DROP}</div>
              <div class="tag">3 parameters</div>
              <h3>Basic model</h3>
              <div class="params">BOD · COD · pH</div>
              <p>A fast estimate for screening when only core parameters are measured.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        if st.button("Open basic model", use_container_width=True):
            go_to("basic_model")
    with c2:
        st.markdown(
            f"""
            <div class="choice rise">
              <div class="badge">{ICON_LAYERS}</div>
              <div class="tag">9 parameters</div>
              <h3>Advanced model</h3>
              <div class="params">+ TSS · NOx-N · NH3-N · TKN · TP · OP-P</div>
              <p>A fuller profile for higher accuracy on complex wastewater.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        if st.button("Open advanced model", use_container_width=True):
            go_to("advanced_model")

    st.markdown(
        '<div class="footnote">Predictions are model estimates intended for research and screening, '
        "not a substitute for direct measurement.</div>",
        unsafe_allow_html=True,
    )

# =============================================================
# Basic page
# =============================================================
elif st.session_state.page == "basic_model":
    if st.button("← Back to home"):
        go_to("home")
    st.markdown("## Basic model · 3 inputs")
    models = load_basic_models()
    basic_files = ["scaler.pkl", "gpr_model.pkl", "catboost_model.pkl",
                   "mlp_model.pkl", "tabnet_model.keras", "lstm_model.keras"]
    tab_single, tab_batch = st.tabs(["Single prediction", "Batch (Excel)"])
    with tab_single:
        if models is None:
            missing_models_notice(basic_files)
        else:
            single_prediction_ui(models, BASIC_COLUMNS, BASIC_DEFAULTS, "Basic")
    with tab_batch:
        if models is None:
            missing_models_notice(basic_files)
        else:
            batch_prediction_ui(models, BASIC_COLUMNS,
                                "basic_model_template.xlsx", "basic_prediction_results.xlsx")

# =============================================================
# Advanced page
# =============================================================
elif st.session_state.page == "advanced_model":
    if st.button("← Back to home"):
        go_to("home")
    st.markdown("## Advanced model · 9 inputs")
    models = load_advanced_models()
    adv_files = ["scaler_9inputs.pkl", "gpr_model_9inputs.pkl", "catboost_model_9inputs.pkl",
                 "mlp_model_9inputs.pkl", "tabnet_model_9inputs.keras", "lstm_model_9inputs.keras"]
    tab_single, tab_batch = st.tabs(["Single prediction", "Batch (Excel)"])
    with tab_single:
        if models is None:
            missing_models_notice(adv_files)
        else:
            single_prediction_ui(models, ADV_COLUMNS, ADV_DEFAULTS, "Advanced")
    with tab_batch:
        if models is None:
            missing_models_notice(adv_files)
        else:
            batch_prediction_ui(models, ADV_COLUMNS,
                                "advanced_model_template.xlsx", "advanced_prediction_results.xlsx")
