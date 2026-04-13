
# ============================================================
# Water Potability - Gradio Web Interface (Step 10)
# Run AFTER the XGBoost pipeline has trained best_pipeline
# ============================================================
# !pip install gradio --quiet

import gradio as gr
import numpy as np
import pandas as pd

# ── The feature engineering function (mirrors Step 2 exactly) ──
def engineer_features(ph, hardness, solids, chloramines,
                      sulfate, conductivity, organic_carbon,
                      trihalomethanes, turbidity):

    row = pd.DataFrame([{
        'ph': ph, 'Hardness': hardness, 'Solids': solids,
        'Chloramines': chloramines, 'Sulfate': sulfate,
        'Conductivity': conductivity, 'Organic_carbon': organic_carbon,
        'Trihalomethanes': trihalomethanes, 'Turbidity': turbidity
    }])

    # Log transforms
    row['log_Solids']       = np.log1p(row['Solids'])
    row['log_Conductivity'] = np.log1p(row['Conductivity'])

    # Ratio features
    row['ph_hardness_ratio']         = row['ph'] / (row['Hardness'] + 1e-6)
    row['solids_conductivity_ratio'] = row['Solids'] / (row['Conductivity'] + 1e-6)
    row['chloramines_sulfate_ratio'] = row['Chloramines'] / (row['Sulfate'] + 1e-6)
    row['organic_turbidity_ratio']   = row['Organic_carbon'] / (row['Turbidity'] + 1e-6)

    # WHO violation flags
    row['ph_violation']              = int((ph < 6.5) or (ph > 8.5))
    row['hardness_violation']        = int(hardness > 300)
    row['trihalomethanes_violation'] = int(trihalomethanes > 80)
    row['turbidity_violation']       = int(turbidity > 4)

    # Composite risk score
    row['risk_score']   = (row['ph_violation'] + row['hardness_violation'] +
                           row['trihalomethanes_violation'] + row['turbidity_violation'])

    # Polynomial interaction
    row['ph_x_hardness'] = ph * hardness

    return row

# ── Prediction function ──
def predict_potability(ph, hardness, solids, chloramines,
                       sulfate, conductivity, organic_carbon,
                       trihalomethanes, turbidity):

    input_df = engineer_features(ph, hardness, solids, chloramines,
                                 sulfate, conductivity, organic_carbon,
                                 trihalomethanes, turbidity)

    prob      = best_pipeline.predict_proba(input_df)[0][1]
    # Use the optimal threshold found in Step 9
    threshold = best_threshold
    label     = 1 if prob >= threshold else 0

    # WHO violation details
    violations = []
    if (ph < 6.5) or (ph > 8.5):
        violations.append(f"⚠️ pH ({ph:.2f}) outside WHO range [6.5 – 8.5]")
    if hardness > 300:
        violations.append(f"⚠️ Hardness ({hardness:.1f}) exceeds 300 mg/L")
    if trihalomethanes > 80:
        violations.append(f"⚠️ Trihalomethanes ({trihalomethanes:.1f}) exceed 80 µg/L")
    if turbidity > 4:
        violations.append(f"⚠️ Turbidity ({turbidity:.2f}) exceeds 4 NTU")

    violation_text = "\n".join(violations) if violations else "✅ No WHO guideline violations detected."

    if label == 1:
        verdict = "✅ POTABLE — Water is predicted safe to drink."
        color   = "green"
    else:
        verdict = "❌ NOT POTABLE — Water is predicted unsafe to drink."
        color   = "red"

    result = (
        f"{verdict}\n\n"
        f"Potability Probability : {prob*100:.1f}%\n"
        f"Decision Threshold     : {threshold:.2f}\n\n"
        f"WHO Guideline Check:\n{violation_text}"
    )
    return result

# ── Gradio Interface ──
with gr.Blocks(title="💧 Water Potability Predictor", theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # 💧 Water Potability Predictor
    ### Predict whether water is safe to drink based on its chemical properties.
    Enter the water quality parameters below and click **Predict**.
    """)

    with gr.Row():
        with gr.Column():
            gr.Markdown("### 🧪 Chemical Parameters")
            ph              = gr.Slider(0.0, 14.0, value=7.0,  step=0.01, label="pH Level")
            hardness        = gr.Slider(50.0, 330.0, value=196.0, step=0.1, label="Hardness (mg/L)")
            solids          = gr.Slider(300.0, 62000.0, value=22000.0, step=10.0, label="Total Dissolved Solids (ppm)")
            chloramines     = gr.Slider(0.0, 14.0, value=7.1, step=0.01, label="Chloramines (ppm)")
            sulfate         = gr.Slider(100.0, 500.0, value=333.0, step=0.1, label="Sulfate (mg/L)")

        with gr.Column():
            gr.Markdown("### 🔬 Additional Parameters")
            conductivity    = gr.Slider(100.0, 800.0, value=426.0, step=0.1, label="Conductivity (µS/cm)")
            organic_carbon  = gr.Slider(2.0, 30.0, value=14.0, step=0.01, label="Organic Carbon (ppm)")
            trihalomethanes = gr.Slider(0.0, 125.0, value=66.0, step=0.1, label="Trihalomethanes (µg/L)")
            turbidity       = gr.Slider(1.4, 7.0, value=3.97, step=0.01, label="Turbidity (NTU)")

    predict_btn = gr.Button("🔍 Predict Potability", variant="primary", size="lg")

    output = gr.Textbox(label="Prediction Result", lines=10, interactive=False)

    predict_btn.click(
        fn=predict_potability,
        inputs=[ph, hardness, solids, chloramines, sulfate,
                conductivity, organic_carbon, trihalomethanes, turbidity],
        outputs=output
    )

    gr.Markdown("""
    ---
    **WHO Guidelines Used:**
    pH: 6.5–8.5 | Hardness: ≤300 mg/L | Trihalomethanes: ≤80 µg/L | Turbidity: ≤4 NTU

    *Model: XGBoost + SMOTE + Optuna Tuning*
    """)

demo.launch(share=True)
