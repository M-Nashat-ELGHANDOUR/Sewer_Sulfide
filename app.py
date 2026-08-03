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
    page_icon="🜍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================
# Design system
# =============================================================
PALETTE = {
    "ink": "#08272E",
    "teal": "#0E8F86",
    "teal_deep": "#0A5D57",
    "blue_deep": "#0C3A54",
    "amber": "#F5A300",
    "amber_deep": "#D98400",
    "text": "#1C2E33",
    "muted": "#5E7176",
    "line": "#D9E3E2",
}

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600;700&family=Sora:wght@600;700;800&display=swap');

html { font-size: 18px; }

html, body, [class*="css"], .stMarkdown, p, span, div, label, input {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

h1, h2, h3, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
  font-family: 'Fraunces', Georgia, serif !important;
  letter-spacing: -0.01em;
  color: #08272E;
}

.block-container { padding-top: 2.2rem; max-width: 1160px; }

/* ---------- Hero ---------- */
.hero {
  border-radius: 20px;
  padding: 38px 40px;
  background: linear-gradient(135deg, #0E8F86 0%, #0A5D57 55%, #0C3A54 100%);
  box-shadow: 0 14px 34px rgba(10,93,87,0.28);
  margin-bottom: 30px;
}
.hero .eyebrow {
  font-family: 'Sora', sans-serif; font-weight: 700;
  font-size: 0.82rem; letter-spacing: 0.22em; text-transform: uppercase;
  color: #8CE6DC; margin-bottom: 12px;
}
.hero h1 { font-size: 3rem; line-height: 1.05; margin: 0 0 14px 0; color: #FFFFFF !important; }
.hero p.lede { color: #DCF1EE; font-size: 1.18rem; max-width: 60ch; margin: 0; line-height: 1.5; }
.hero .rule { height: 5px; width: 96px; border-radius: 4px; background: #F5A300; margin-top: 20px; }

/* ---------- Bold choice cards ---------- */
.choice {
  border-radius: 18px;
  padding: 30px 30px 26px 30px;
  height: 100%;
  color: #FFFFFF;
  box-shadow: 0 12px 30px rgba(8,39,46,0.22);
}
.choice.basic { background: linear-gradient(150deg, #12A79B 0%, #0A5D57 100%); }
.choice.adv   { background: linear-gradient(150deg, #1C6E9C 0%, #0C3A54 100%); }
.choice .tag {
  display:inline-block; font-family: 'Sora', sans-serif; font-weight: 700;
  font-size: 0.78rem; letter-spacing: 0.14em; text-transform: uppercase;
  color: #08272E; background: #F5A300; padding: 4px 12px; border-radius: 999px; margin-bottom: 14px;
}
.choice h3 { font-size: 1.85rem; margin: 0 0 10px 0; color: #FFFFFF !important; }
.choice .params { font-family:'Sora', sans-serif; font-weight:700; color:#FFD97A; font-size:1.02rem; letter-spacing:0.03em; }
.choice p { color: rgba(255,255,255,0.92); font-size: 1.02rem; margin: 8px 0 0 0; line-height: 1.55; }

/* ---------- Result readout ---------- */
.result {
  border-radius: 18px;
  padding: 34px 30px;
  background: linear-gradient(150deg, #0B3138 0%, #08272E 100%);
  box-shadow: 0 14px 34px rgba(8,39,46,0.3);
  text-align: center;
}
.result .label {
  font-family:'Sora', sans-serif; font-weight:700; font-size:0.9rem; letter-spacing:0.18em;
  text-transform: uppercase; color: #7FD8CE; margin-bottom: 10px;
}
.result .value {
  font-family:'Sora', sans-serif; font-weight:800;
  font-size: 5rem; line-height: 1; color: #F5A300;
  font-variant-numeric: lining-nums; letter-spacing: 0.01em;
}
.result .unit { font-size: 1.5rem; color: #DCF1EE; font-weight:600; }
.result .sub { color: #B9D6D2; font-size: 1.05rem; margin-top: 12px; }

/* ---------- Buttons ---------- */
.stButton > button {
  border-radius: 12px;
  border: 2px solid #0E8F86;
  color: #0A5D57;
  font-weight: 700;
  font-size: 1.05rem;
  padding: 0.6rem 1.1rem;
  transition: all .15s ease;
}
.stButton > button:hover { background: #0E8F86 !important; color: #FFFFFF !important; border-color:#0E8F86 !important; }
.stButton > button[kind="primary"] {
  background: #F5A300 !important; border-color: #F5A300 !important; color: #08272E !important;
  font-size: 1.12rem; padding: 0.7rem 1.4rem;
}
.stButton > button[kind="primary"]:hover { background: #D98400 !important; border-color:#D98400 !important; color:#FFFFFF !important; }

/* ---------- Inputs ---------- */
.stNumberInput label, .stFileUploader label { font-size: 1.05rem !important; font-weight: 600 !important; color:#1C2E33 !important; }
.stNumberInput input { font-size: 1.1rem !important; }

/* ---------- Tabs ---------- */
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] { font-size: 1.05rem; font-weight: 700; padding: 8px 18px; }
.stTabs [aria-selected="true"] { color: #0A5D57 !important; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] { background: #F2F8F7; border-right: 1px solid #D9E3E2; }
section[data-testid="stSidebar"] * { font-size: 1.02rem; }

/* ---------- Section headings on pages ---------- */
h2 { font-size: 2.1rem !important; }
.footnote { color: #5E7176; font-size: 0.95rem; border-top:1px solid #D9E3E2; padding-top: 16px; margin-top: 34px; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

plt.rcParams.update({
    "font.size": 12,
    "axes.edgecolor": PALETTE["line"],
    "axes.labelcolor": PALETTE["text"],
    "xtick.color": PALETTE["text"],
    "ytick.color": PALETTE["text"],
    "figure.facecolor": "white",
    "axes.facecolor": "white",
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
        <div class="result">
            <div class="label">Final ensemble prediction · {context_label}</div>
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
    colors = [PALETTE["teal"]] * 5 + [PALETTE["amber"]]

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    bars = ax.bar(labels, values, color=colors, width=0.64)
    ax.set_ylabel("Concentration (mg/L)", fontsize=13)
    ax.set_ylim(0, max(values) * 1.28 if max(values) > 0 else 1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=PALETTE["line"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=12)
    for i, bar in enumerate(bars):
        y = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, y, f"{y:.3f}",
                ha="center", va="bottom", fontsize=11,
                fontweight="bold" if i == 5 else "normal",
                color=PALETTE["ink"] if i == 5 else PALETTE["muted"])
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
# Navigation (instant, single click)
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
    st.markdown("### Model guide")
    st.markdown("**Basic** — 3 parameters (BOD, COD, pH). A quick estimate when data is limited.")
    st.markdown("**Advanced** — 9 parameters (adds TSS, NOx-N, NH3-N, TKN, TP, OP-P). Higher accuracy for complex profiles.")
    st.markdown("---")
    st.markdown("### Input modes")
    st.markdown("**Single value** — enter parameters for one sample.")
    st.markdown("**Batch (Excel)** — upload a sheet to process many samples at once.")
    st.markdown("---")
    st.caption("Each prediction averages five models: GPR, CatBoost, MLP, TabNet, and LSTM.")

# =============================================================
# Home
# =============================================================
if st.session_state.page == "home":
    st.markdown(
        """
        <div class="hero">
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
            """
            <div class="choice basic">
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
            """
            <div class="choice adv">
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
