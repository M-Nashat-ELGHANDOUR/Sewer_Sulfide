import io
import warnings

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from matplotlib import font_manager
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
# Design system (colors, type, components)
# =============================================================
PALETTE = {
    "ink": "#0B1F26",
    "teal": "#0E6E6A",
    "teal_deep": "#0A4F4C",
    "sulfur": "#E8A400",
    "sulfur_soft": "#FBEFC9",
    "bg": "#F4F7F6",
    "card": "#FFFFFF",
    "line": "#E2E8E7",
    "text": "#22343A",
    "muted": "#6A7C81",
}

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');

:root {
  --ink: #0B1F26;
  --teal: #0E6E6A;
  --teal-deep: #0A4F4C;
  --sulfur: #E8A400;
  --sulfur-soft: #FBEFC9;
  --line: #E2E8E7;
  --text: #22343A;
  --muted: #6A7C81;
}

html, body, [class*="css"], .stMarkdown, p, span, div, label, input {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

h1, h2, h3, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
  font-family: 'Fraunces', Georgia, serif !important;
  letter-spacing: -0.01em;
  color: var(--ink);
}

.block-container { padding-top: 2.2rem; max-width: 1120px; }

/* Hero band */
.hero {
  border: 1px solid var(--line);
  border-radius: 16px;
  padding: 30px 34px;
  background:
    radial-gradient(120% 140% at 100% 0%, rgba(14,110,106,0.08) 0%, rgba(14,110,106,0) 55%),
    linear-gradient(180deg, #FFFFFF 0%, #FBFDFD 100%);
  box-shadow: 0 1px 2px rgba(11,31,38,0.04);
  margin-bottom: 26px;
}
.hero .eyebrow {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.74rem;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--teal);
  margin-bottom: 10px;
}
.hero h1 { font-size: 2.35rem; line-height: 1.08; margin: 0 0 10px 0; }
.hero p.lede { color: var(--muted); font-size: 1.02rem; max-width: 62ch; margin: 0; }
.hero .rule {
  height: 3px; width: 68px; border-radius: 3px;
  background: linear-gradient(90deg, var(--sulfur) 0%, var(--teal) 100%);
  margin: 16px 0 0 0;
}

/* Model choice cards on the home screen */
.choice {
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 24px 24px 20px 24px;
  background: var(--card);
  height: 100%;
  transition: border-color .15s ease, box-shadow .15s ease, transform .15s ease;
}
.choice:hover { border-color: var(--teal); box-shadow: 0 8px 24px rgba(11,31,38,0.07); transform: translateY(-2px); }
.choice .tag {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase;
  color: var(--teal); margin-bottom: 8px;
}
.choice h3 { font-size: 1.3rem; margin: 0 0 6px 0; }
.choice .count { font-family:'IBM Plex Mono', monospace; color: var(--sulfur); font-weight:600; }
.choice p { color: var(--muted); font-size: 0.92rem; margin: 6px 0 0 0; line-height: 1.5; }

/* Result readout */
.result {
  border: 1px solid var(--line);
  border-top: 4px solid var(--sulfur);
  border-radius: 14px;
  padding: 26px 28px;
  background: linear-gradient(180deg, #FFFFFF 0%, #FFFDF6 100%);
  text-align: center;
}
.result .label {
  font-family:'IBM Plex Mono', monospace; font-size:0.75rem; letter-spacing:0.14em;
  text-transform: uppercase; color: var(--muted); margin-bottom: 4px;
}
.result .value {
  font-family:'IBM Plex Mono', monospace; font-weight:600;
  font-size: 3.3rem; line-height: 1; color: var(--ink);
}
.result .unit { font-size: 1.1rem; color: var(--muted); font-weight:500; }
.result .sub { color: var(--muted); font-size: 0.9rem; margin-top: 8px; }

/* Buttons */
.stButton > button {
  border-radius: 10px;
  border: 1px solid var(--line);
  font-weight: 600;
  padding: 0.5rem 1rem;
}
.stButton > button[kind="primary"] {
  background: var(--teal) !important;
  border-color: var(--teal) !important;
}
.stButton > button[kind="primary"]:hover {
  background: var(--teal-deep) !important;
  border-color: var(--teal-deep) !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] {
  border-radius: 9px 9px 0 0; padding: 6px 14px; font-weight: 600;
}

/* Sidebar */
section[data-testid="stSidebar"] { background: #FBFDFD; border-right: 1px solid var(--line); }

/* Footer note */
.footnote { color: var(--muted); font-size: 0.82rem; border-top:1px solid var(--line); padding-top: 14px; margin-top: 30px; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Match the chart to the palette
plt.rcParams.update({
    "font.size": 11,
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
# Prediction (shared for 3 and 9 input models)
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
    return {
        "GPR": p_gpr, "CatBoost": p_cat, "MLP": p_mlp,
        "TabNet": p_tab, "LSTM": p_lstm, "Ensemble": ensemble,
    }


# =============================================================
# Reusable UI pieces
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
    colors = [PALETTE["teal"]] * 5 + [PALETTE["sulfur"]]

    fig, ax = plt.subplots(figsize=(9, 4.3))
    bars = ax.bar(labels, values, color=colors, width=0.62)
    ax.set_ylabel("Concentration (mg/L)")
    ax.set_ylim(0, max(values) * 1.28 if max(values) > 0 else 1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=PALETTE["line"], linewidth=0.8)
    ax.set_axisbelow(True)

    for i, bar in enumerate(bars):
        y = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2, y, f"{y:.3f}",
            ha="center", va="bottom",
            fontsize=10, fontweight="bold" if i == 5 else "normal",
            color=PALETTE["ink"] if i == 5 else PALETTE["muted"],
        )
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
    st.download_button(
        "Download Excel template",
        data=get_template_excel(columns),
        file_name=template_name,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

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
            data_row = [row[c] for c in columns]
            results.append(predict_with_models(models, data_row)["Ensemble"])
            progress.progress((i + 1) / len(df))
        out = df.copy()
        out["Predicted_Sulfide_mg_L"] = results
        st.dataframe(out, use_container_width=True)
        st.download_button(
            "Download results",
            data=convert_df_to_excel(out),
            file_name=results_name,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


def missing_models_notice(filenames):
    st.error("The model files for this mode were not found in the app folder.")
    st.markdown("Add the following files to the repository, then reload:")
    st.code("\n".join(filenames), language="text")


# =============================================================
# Column definitions and defaults
# =============================================================
BASIC_COLUMNS = ["BOD", "COD", "pH"]
BASIC_DEFAULTS = {"BOD": 154.0, "COD": 314.0, "pH": 6.5}

ADV_COLUMNS = ["BOD", "COD", "pH", "TSS", "NOx-N", "NH3-N", "TKN", "TP", "OP-P"]
ADV_DEFAULTS = {
    "BOD": 290.0, "COD": 480.0, "pH": 7.0, "TSS": 272.5, "NOx-N": 0.9,
    "NH3-N": 24.6, "TKN": 39.4, "TP": 5.24, "OP-P": 2.08,
}

# =============================================================
# Navigation state
# =============================================================
if "page" not in st.session_state:
    st.session_state.page = "home"

def go_to(page):
    st.session_state.page = page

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
            <div class="choice">
              <div class="tag">3 parameters</div>
              <h3>Basic model</h3>
              <p><span class="count">BOD · COD · pH</span><br>A fast estimate for screening when only core parameters are measured.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open basic model", use_container_width=True):
            go_to("basic_model")
    with c2:
        st.markdown(
            """
            <div class="choice">
              <div class="tag">9 parameters</div>
              <h3>Advanced model</h3>
              <p><span class="count">+ TSS · NOx-N · NH3-N · TKN · TP · OP-P</span><br>A fuller profile for higher accuracy on complex wastewater.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open advanced model", use_container_width=True):
            go_to("advanced_model")

    st.markdown(
        '<div class="footnote">Predictions are model estimates intended for research and screening, '
        "not a substitute for direct measurement.</div>",
        unsafe_allow_html=True,
    )

# =============================================================
# Basic model page
# =============================================================
elif st.session_state.page == "basic_model":
    if st.button("← Back to home"):
        go_to("home")
    st.markdown("## Basic model · 3 inputs")

    models = load_basic_models()
    tab_single, tab_batch = st.tabs(["Single prediction", "Batch (Excel)"])
    with tab_single:
        if models is None:
            missing_models_notice(
                ["scaler.pkl", "gpr_model.pkl", "catboost_model.pkl",
                 "mlp_model.pkl", "tabnet_model.keras", "lstm_model.keras"]
            )
        else:
            single_prediction_ui(models, BASIC_COLUMNS, BASIC_DEFAULTS, "Basic")
    with tab_batch:
        if models is None:
            missing_models_notice(
                ["scaler.pkl", "gpr_model.pkl", "catboost_model.pkl",
                 "mlp_model.pkl", "tabnet_model.keras", "lstm_model.keras"]
            )
        else:
            batch_prediction_ui(models, BASIC_COLUMNS,
                                "basic_model_template.xlsx", "basic_prediction_results.xlsx")

# =============================================================
# Advanced model page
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
