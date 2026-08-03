---
title: Sewer Sulfide Prediction
emoji: 🜍
colorFrom: green
colorTo: yellow
sdk: streamlit
sdk_version: 1.40.1
app_file: app.py
pinned: false
---

# Sewer Sulfide Prediction

An ensemble machine learning tool that estimates dissolved sulfide (S²⁻)
concentration in sewer wastewater from routine quality parameters.

The final prediction is the average of five models: Gaussian Process
Regression (GPR), CatBoost, MLP, TabNet, and LSTM.

## Modes
- **Basic model** — 3 inputs: BOD, COD, pH.
- **Advanced model** — 9 inputs: BOD, COD, pH, TSS, NOx-N, NH3-N, TKN, TP, OP-P.

Each mode supports single-sample entry and batch prediction from an Excel file.

## Required model files
Place these files in the repository root next to `app.py`.

Basic model:
`scaler.pkl`, `gpr_model.pkl`, `catboost_model.pkl`, `mlp_model.pkl`,
`tabnet_model.keras`, `lstm_model.keras`

Advanced model:
`scaler_9inputs.pkl`, `gpr_model_9inputs.pkl`, `catboost_model_9inputs.pkl`,
`mlp_model_9inputs.pkl`, `tabnet_model_9inputs.keras`, `lstm_model_9inputs.keras`
