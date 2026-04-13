---
title: Water Potability Predictor
emoji: 💧
colorFrom: blue
colorTo: red
sdk: gradio
app_file: app.py
pinned: false
---

# 💧 Water Potability Predictor

Predict whether water is **safe to drink** based on 9 chemical properties.

## Model
- **Algorithm:** XGBoost Classifier
- **Preprocessing:** Class-conditional median imputation + Winsorization
- **Features:** 21 total (9 original + 12 engineered)
- **Class Imbalance:** Handled via SMOTE oversampling
- **Tuning:** Optuna Bayesian optimization (50 trials)
- **Threshold:** Optimized for F1-Macro

## Input Parameters
| Parameter | Unit | WHO Guideline |
|---|---|---|
| pH | — | 6.5 – 8.5 |
| Hardness | mg/L | ≤ 300 |
| Total Dissolved Solids | ppm | — |
| Chloramines | ppm | — |
| Sulfate | mg/L | — |
| Conductivity | µS/cm | — |
| Organic Carbon | ppm | — |
| Trihalomethanes | µg/L | ≤ 80 |
| Turbidity | NTU | ≤ 4 |

## Dataset
[Water Potability Dataset](https://www.kaggle.com/datasets/adityakadiwal/water-potability) — 3,276 water samples.
