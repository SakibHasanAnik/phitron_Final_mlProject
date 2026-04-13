# ============================================================
# app.py — Water Potability Predictor
# Hugging Face Spaces Deployment
# ============================================================

import gradio as gr
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from sklearn.metrics import f1_score

def load_and_train():
    df = pd.read_csv("water_potability.csv")

    # Class-conditional median imputation
    for col in ['ph', 'Sulfate', 'Trihalomethanes']:
        for cls in [0, 1]:
            median_val = df.loc[df['Potability'] == cls, col].median()
            mask = (df['Potability'] == cls) & (df[col].isnull())
            df.loc[mask, col] = median_val

    # Feature engineering
    df['log_Solids']                = np.log1p(df['Solids'])
    df['log_Conductivity']          = np.log1p(df['Conductivity'])
    df['ph_hardness_ratio']         = df['ph'] / (df['Hardness'] + 1e-6)
    df['solids_conductivity_ratio'] = df['Solids'] / (df['Conductivity'] + 1e-6)
    df['chloramines_sulfate_ratio'] = df['Chloramines'] / (df['Sulfate'] + 1e-6)
    df['organic_turbidity_ratio']   = df['Organic_carbon'] / (df['Turbidity'] + 1e-6)
    df['ph_violation']              = ((df['ph'] < 6.5) | (df['ph'] > 8.5)).astype(int)
    df['hardness_violation']        = (df['Hardness'] > 300).astype(int)
    df['trihalomethanes_violation'] = (df['Trihalomethanes'] > 80).astype(int)
    df['turbidity_violation']       = (df['Turbidity'] > 4).astype(int)
    df['risk_score']                = (df['ph_violation'] + df['hardness_violation'] +
                                       df['trihalomethanes_violation'] + df['turbidity_violation'])
    df['ph_x_hardness']             = df['ph'] * df['Hardness']

    # Winsorization
    for col in ['ph','Hardness','Solids','Chloramines','Sulfate',
                'Conductivity','Organic_carbon','Trihalomethanes','Turbidity']:
        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lo, hi)

    X = df.drop('Potability', axis=1)
    y = df['Potability']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    # Best params from Optuna tuning
    best_params = {
        'n_estimators':     610,
        'max_depth':        6,
        'learning_rate':    0.017253992105179184,
        'subsample':        0.9996467385418862,
        'colsample_bytree': 0.6374210164112423,
        'reg_alpha':        0.0014559745922483392,
        'reg_lambda':       1.8522190140306949,
        'min_child_weight': 9,
        'scale_pos_weight': 2.9113908506671047,
    }

    model = ImbPipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler',  StandardScaler()),
        ('smote',   SMOTE(random_state=42, k_neighbors=5)),
        ('model',   XGBClassifier(
                        **best_params,
                        eval_metric='logloss',
                        random_state=42,
                        n_jobs=-1
                    ))
    ])
    model.fit(X_train, y_train)

    # Find optimal threshold
    y_prob = model.predict_proba(X_test)[:, 1]
    thresholds = np.arange(0.30, 0.71, 0.02)
    f1s = [f1_score(y_test, (y_prob >= t).astype(int), average='macro')
           for t in thresholds]
    threshold = float(thresholds[np.argmax(f1s)])

    return model, threshold

print("Training model, please wait...")
best_pipeline, best_threshold = load_and_train()
print(f"Model ready. Optimal threshold: {best_threshold:.2f}")


# ── Feature engineering for a single input row ───────────────
def engineer_features(ph, hardness, solids, chloramines,
                      sulfate, conductivity, organic_carbon,
                      trihalomethanes, turbidity):
    row = pd.DataFrame([{
        'ph': ph, 'Hardness': hardness, 'Solids': solids,
        'Chloramines': chloramines, 'Sulfate': sulfate,
        'Conductivity': conductivity, 'Organic_carbon': organic_carbon,
        'Trihalomethanes': trihalomethanes, 'Turbidity': turbidity
    }])
    row['log_Solids']                = np.log1p(row['Solids'])
    row['log_Conductivity']          = np.log1p(row['Conductivity'])
    row['ph_hardness_ratio']         = row['ph'] / (row['Hardness'] + 1e-6)
    row['solids_conductivity_ratio'] = row['Solids'] / (row['Conductivity'] + 1e-6)
    row['chloramines_sulfate_ratio'] = row['Chloramines'] / (row['Sulfate'] + 1e-6)
    row['organic_turbidity_ratio']   = row['Organic_carbon'] / (row['Turbidity'] + 1e-6)
    row['ph_violation']              = int((ph < 6.5) or (ph > 8.5))
    row['hardness_violation']        = int(hardness > 300)
    row['trihalomethanes_violation'] = int(trihalomethanes > 80)
    row['turbidity_violation']       = int(turbidity > 4)
    row['risk_score']                = (row['ph_violation'] + row['hardness_violation'] +
                                        row['trihalomethanes_violation'] + row['turbidity_violation'])
    row['ph_x_hardness']             = ph * hardness
    return row


# ── Prediction function ───────────────────────────────────────
def predict_potability(ph, hardness, solids, chloramines,
                       sulfate, conductivity, organic_carbon,
                       trihalomethanes, turbidity):

    input_df = engineer_features(ph, hardness, solids, chloramines,
                                 sulfate, conductivity, organic_carbon,
                                 trihalomethanes, turbidity)

    prob  = best_pipeline.predict_proba(input_df)[0][1]
    label = 1 if prob >= best_threshold else 0

    violations = []
    if (ph < 6.5) or (ph > 8.5):
        violations.append(f"⚠️  pH ({ph:.2f}) is outside WHO safe range [6.5 – 8.5]")
    if hardness > 300:
        violations.append(f"⚠️  Hardness ({hardness:.1f} mg/L) exceeds 300 mg/L")
    if trihalomethanes > 80:
        violations.append(f"⚠️  Trihalomethanes ({trihalomethanes:.1f} µg/L) exceed 80 µg/L")
    if turbidity > 4:
        violations.append(f"⚠️  Turbidity ({turbidity:.2f} NTU) exceeds 4 NTU")

    violation_text = "\n".join(violations) if violations else "✅  No WHO guideline violations detected."

    verdict = ("✅  POTABLE — Water is predicted SAFE to drink."
               if label == 1 else
               "❌  NOT POTABLE — Water is predicted UNSAFE to drink.")

    return (
        f"{verdict}\n\n"
        f"📊 Potability Probability : {prob*100:.1f}%\n"
        f"🎯 Decision Threshold     : {best_threshold:.2f}\n\n"
        f"🔍 WHO Guideline Check:\n{violation_text}"
    )


# ── Gradio UI ─────────────────────────────────────────────────
with gr.Blocks(title="💧 Water Potability Predictor", theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # 💧 Water Potability Predictor
    **Predict whether water is safe to drink based on chemical analysis.**
    Adjust the sliders to match your water sample's measurements, then click **Predict**.
    """)

    with gr.Row():
        with gr.Column():
            gr.Markdown("### 🧪 Physical & Chemical Properties")
            ph              = gr.Slider(0.0,   14.0,    value=7.0,     step=0.01, label="pH Level  (WHO: 6.5–8.5)")
            hardness        = gr.Slider(50.0,  330.0,   value=196.0,   step=0.1,  label="Hardness (mg/L)  (WHO: ≤300)")
            solids          = gr.Slider(300.0, 62000.0, value=22000.0, step=10.0, label="Total Dissolved Solids (ppm)")
            chloramines     = gr.Slider(0.0,   14.0,    value=7.1,     step=0.01, label="Chloramines (ppm)")
            sulfate         = gr.Slider(100.0, 500.0,   value=333.0,   step=0.1,  label="Sulfate (mg/L)")

        with gr.Column():
            gr.Markdown("### 🔬 Trace Parameters")
            conductivity    = gr.Slider(100.0, 800.0,   value=426.0,   step=0.1,  label="Conductivity (µS/cm)")
            organic_carbon  = gr.Slider(2.0,   30.0,    value=14.0,    step=0.01, label="Organic Carbon (ppm)")
            trihalomethanes = gr.Slider(0.0,   125.0,   value=66.0,    step=0.1,  label="Trihalomethanes (µg/L)  (WHO: ≤80)")
            turbidity       = gr.Slider(1.4,   7.0,     value=3.97,    step=0.01, label="Turbidity (NTU)  (WHO: ≤4)")

    predict_btn = gr.Button("🔍  Predict Potability", variant="primary", size="lg")

    output = gr.Textbox(label="📋 Prediction Result", lines=12, interactive=False)

    predict_btn.click(
        fn=predict_potability,
        inputs=[ph, hardness, solids, chloramines, sulfate,
                conductivity, organic_carbon, trihalomethanes, turbidity],
        outputs=output
    )

    gr.Markdown("""
    ---
    **Dataset:** Water Potability Dataset (3,276 samples) &nbsp;|&nbsp;
    **Model:** XGBoost + SMOTE + Optuna Hyperparameter Tuning &nbsp;|&nbsp;
    **Features:** 21 (9 original + 12 engineered)
    """)

if __name__ == "__main__":
    demo.launch()
