"""
Diabetes Prediction Flask API
Endpoints:
  GET  /           → Web UI
  POST /predict    → JSON prediction
  GET  /health     → API health check
  GET  /model-info → Model metadata
"""

import os, json, joblib
import numpy as np
from flask import Flask, request, jsonify, render_template_string, send_from_directory

# ─── Load model artifacts ─────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE_DIR, 'model')

model       = joblib.load(os.path.join(MODEL_DIR, 'diabetes_model.pkl'))
scaler      = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
feat_cols   = joblib.load(os.path.join(MODEL_DIR, 'feature_cols.pkl'))

with open(os.path.join(MODEL_DIR, 'model_summary.json')) as f:
    model_summary = json.load(f)

app = Flask(__name__)

# ─── Helper ───────────────────────────────────────────────────────────────
def build_features(data: dict) -> np.ndarray:
    pregnancies = float(data['pregnancies'])
    glucose     = float(data['glucose'])
    blood_pressure = float(data['blood_pressure'])
    skin_thickness = float(data['skin_thickness'])
    insulin     = float(data['insulin'])
    bmi         = float(data['bmi'])
    dpf         = float(data['diabetes_pedigree_function'])
    age         = float(data['age'])

    bmi_cat = 0 if bmi < 18.5 else 1 if bmi < 25 else 2 if bmi < 30 else 3
    age_grp = 0 if age < 30  else 1 if age < 45 else 2 if age < 60 else 3
    glucose_bmi     = glucose * bmi / 1000
    insulin_glucose = insulin / (glucose + 1)
    preg_age        = pregnancies / (age + 1)

    feat = [
        pregnancies, glucose, blood_pressure, skin_thickness, insulin,
        bmi, dpf, age,
        bmi_cat, age_grp, glucose_bmi, insulin_glucose, preg_age
    ]
    return np.array(feat).reshape(1, -1)

def risk_factors(data: dict) -> list:
    flags = []
    if float(data['glucose']) >= 140:
        flags.append('High glucose level (≥140 mg/dL)')
    if float(data['bmi']) >= 30:
        flags.append(f"Obese BMI ({float(data['bmi']):.1f} ≥ 30)")
    if float(data['age']) >= 45:
        flags.append(f"Age ≥ 45 ({int(float(data['age']))} years)")
    if float(data['blood_pressure']) >= 90:
        flags.append('Elevated blood pressure (≥90 mmHg)')
    if float(data['diabetes_pedigree_function']) >= 0.5:
        flags.append('Significant family history (DPF ≥ 0.5)')
    if float(data['insulin']) >= 200:
        flags.append('High insulin level (≥200 μIU/mL)')
    return flags

# ─── Routes ───────────────────────────────────────────────────────────────

@app.route('/health')
def health():
    return jsonify({'status': 'healthy', 'model': model_summary['best_model'],
                    'version': '1.0.0'})

@app.route('/model-info')
def model_info():
    return jsonify(model_summary)

@app.route('/predict', methods=['POST'])
def predict():
    """
    Accepts JSON:
    {
      "pregnancies": 2,
      "glucose": 120,
      "blood_pressure": 70,
      "skin_thickness": 20,
      "insulin": 80,
      "bmi": 28.5,
      "diabetes_pedigree_function": 0.45,
      "age": 35
    }
    Returns:
    {
      "prediction": 0 | 1,
      "label": "No Diabetes" | "Diabetes",
      "probability": { "no_diabetes": 0.72, "diabetes": 0.28 },
      "risk_level": "Low" | "Moderate" | "High",
      "risk_factors": [...],
      "recommendation": "..."
    }
    """
    try:
        data = request.get_json(force=True)

        # Validate required fields
        required = ['pregnancies','glucose','blood_pressure','skin_thickness',
                    'insulin','bmi','diabetes_pedigree_function','age']
        missing = [f for f in required if f not in data]
        if missing:
            return jsonify({'error': f'Missing fields: {missing}'}), 400

        X = build_features(data)
        X_sc = scaler.transform(X)

        pred   = int(model.predict(X_sc)[0])
        prob   = model.predict_proba(X_sc)[0]
        p_diab = float(prob[1])
        p_none = float(prob[0])

        risk_level = ('Low' if p_diab < 0.30
                      else 'Moderate' if p_diab < 0.60
                      else 'High')

        rec_map = {
            'Low':      'Maintain a healthy lifestyle. Regular annual checkups recommended.',
            'Moderate': 'Consult a physician. Consider lifestyle modifications including diet & exercise.',
            'High':     'Seek immediate medical consultation. Comprehensive diabetes screening advised.',
        }

        return jsonify({
            'prediction':   pred,
            'label':        'Diabetes' if pred == 1 else 'No Diabetes',
            'probability':  {'no_diabetes': round(p_none, 4), 'diabetes': round(p_diab, 4)},
            'risk_level':   risk_level,
            'risk_factors': risk_factors(data),
            'recommendation': rec_map[risk_level],
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/model/output/<filename>')
def serve_plot(filename):
    return send_from_directory(os.path.join(MODEL_DIR, 'output'), filename)

# ─── Embedded Web UI ──────────────────────────────────────────────────────
# HTML = open(os.path.join(BASE_DIR, 'templates', 'index.html')).read()
HTML = open(os.path.join(BASE_DIR, 'templates', 'index.html'), encoding='utf-8').read()

@app.route('/')
def index():
    return render_template_string(HTML, model_info=model_summary)

if __name__ == '__main__':
    print("\n  🩺 Diabetes Prediction API")
    print(f"  Model  : {model_summary['best_model']}")
    print(f"  AUC    : {model_summary['roc_auc']}")
    print(f"  Server : http://127.0.0.1:5000\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
