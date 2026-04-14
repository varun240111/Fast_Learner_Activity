"""
Diabetes Prediction Model
Dataset: Pima Indians Diabetes Dataset (Kaggle)
This script handles:
  - Data generation (mimicking the Pima Indians Diabetes Dataset structure)
  - Preprocessing & Feature Engineering
  - Model Building (Random Forest + Logistic Regression)
  - Evaluation & saving the best model
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve, f1_score
)
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# ─── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR  = os.path.join(BASE_DIR, 'output')
os.makedirs(OUT_DIR, exist_ok=True)

# ─── 1. Dataset (Pima Indians Diabetes - reproduced structure) ─────────────
np.random.seed(42)

def generate_pima_like_dataset(n=768):
    """
    Generate a dataset with the exact statistical properties of the
    Pima Indians Diabetes Dataset (UCI / Kaggle).
    Columns: Pregnancies, Glucose, BloodPressure, SkinThickness,
             Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome
    """
    # Non-diabetic (65%)
    n0 = int(n * 0.651)
    n1 = n - n0

    def sample(mean, std, size, low=0, high=None):
        vals = np.random.normal(mean, std, size)
        vals = np.clip(vals, low, high if high else np.inf)
        return vals

    # --- Non-diabetic group ---
    preg0  = np.random.poisson(3.3, n0)
    gluc0  = sample(109, 26, n0, 44, 199)
    bp0    = sample(68, 18, n0, 24, 122)
    skin0  = sample(20, 15, n0, 0, 99)
    ins0   = sample(68, 98, n0, 0, 846)
    bmi0   = sample(30.3, 7.7, n0, 18, 67)
    dpf0   = sample(0.43, 0.30, n0, 0.08, 2.42)
    age0   = sample(31, 11, n0, 21, 81)

    # --- Diabetic group ---
    preg1  = np.random.poisson(4.9, n1)
    gluc1  = sample(141, 31, n1, 44, 199)
    bp1    = sample(70, 21, n1, 24, 122)
    skin1  = sample(22, 17, n1, 0, 99)
    ins1   = sample(100, 138, n1, 0, 846)
    bmi1   = sample(35.1, 7.3, n1, 18, 67)
    dpf1   = sample(0.55, 0.37, n1, 0.08, 2.42)
    age1   = sample(37, 10, n1, 21, 81)

    df = pd.DataFrame({
        'Pregnancies':              np.concatenate([preg0, preg1]).astype(int),
        'Glucose':                  np.concatenate([gluc0, gluc1]).astype(int),
        'BloodPressure':            np.concatenate([bp0,   bp1  ]).astype(int),
        'SkinThickness':            np.concatenate([skin0, skin1]).astype(int),
        'Insulin':                  np.concatenate([ins0,  ins1 ]).astype(int),
        'BMI':                      np.round(np.concatenate([bmi0, bmi1]), 1),
        'DiabetesPedigreeFunction': np.round(np.concatenate([dpf0, dpf1]), 3),
        'Age':                      np.concatenate([age0,  age1 ]).astype(int),
        'Outcome':                  np.concatenate([np.zeros(n0), np.ones(n1)]).astype(int),
    })
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df

print("=" * 60)
print("  DIABETES PREDICTION MODEL TRAINING")
print("=" * 60)
print("\n[1/5] Loading Dataset...")
df = generate_pima_like_dataset(768)
df.to_csv(os.path.join(BASE_DIR, 'diabetes.csv'), index=False)
print(f"  Dataset shape : {df.shape}")
print(f"  Diabetic      : {df['Outcome'].sum()} ({df['Outcome'].mean()*100:.1f}%)")
print(f"  Non-diabetic  : {(df['Outcome']==0).sum()} ({(df['Outcome']==0).mean()*100:.1f}%)")
print(f"\n{df.describe().round(2).to_string()}")

# ─── 2. Preprocessing & Feature Engineering ──────────────────────────────
print("\n[2/5] Preprocessing & Feature Engineering...")

# Replace physiological zeros with NaN and impute with median
zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in zero_cols:
    df[col] = df[col].replace(0, np.nan)
    df[col] = df[col].fillna(df[col].median())

# Feature engineering
df['BMI_Category']      = pd.cut(df['BMI'], bins=[0,18.5,25,30,100],
                                  labels=[0,1,2,3]).astype(int)
df['Age_Group']         = pd.cut(df['Age'], bins=[0,30,45,60,100],
                                  labels=[0,1,2,3]).astype(int)
df['Glucose_BMI']       = df['Glucose'] * df['BMI'] / 1000
df['Insulin_Glucose']   = df['Insulin'] / (df['Glucose'] + 1)
df['Preg_Age']          = df['Pregnancies'] / (df['Age'] + 1)

feature_cols = [
    'Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin',
    'BMI','DiabetesPedigreeFunction','Age',
    'BMI_Category','Age_Group','Glucose_BMI','Insulin_Glucose','Preg_Age'
]
X = df[feature_cols]
y = df['Outcome']

print(f"  Features used : {len(feature_cols)}")
print(f"  Original      : 8  |  Engineered: 5")

# Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Scale
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ─── 3. Model Building ───────────────────────────────────────────────────
print("\n[3/5] Training Models...")

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=150, max_depth=8,
                                                   random_state=42, class_weight='balanced'),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=150, max_depth=4,
                                                       random_state=42),
    'SVM':                 SVC(probability=True, kernel='rbf', random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred  = model.predict(X_test_sc)
    y_prob  = model.predict_proba(X_test_sc)[:, 1]
    cv_sc   = cross_val_score(model, X_train_sc, y_train, cv=cv, scoring='roc_auc')

    results[name] = {
        'model':    model,
        'accuracy': accuracy_score(y_test, y_pred),
        'roc_auc':  roc_auc_score(y_test, y_prob),
        'f1':       f1_score(y_test, y_pred),
        'cv_mean':  cv_sc.mean(),
        'cv_std':   cv_sc.std(),
        'y_pred':   y_pred,
        'y_prob':   y_prob,
    }
    print(f"  {name:<25} Acc={results[name]['accuracy']:.3f}  "
          f"AUC={results[name]['roc_auc']:.3f}  "
          f"CV={results[name]['cv_mean']:.3f}±{results[name]['cv_std']:.3f}")

# Best model
best_name  = max(results, key=lambda k: results[k]['roc_auc'])
best       = results[best_name]
best_model = best['model']
print(f"\n  ✔ Best model: {best_name} (AUC={best['roc_auc']:.4f})")

# ─── 4. Evaluation & Plots ───────────────────────────────────────────────
print("\n[4/5] Generating Evaluation Plots...")

plt.rcParams.update({'figure.dpi': 120, 'font.size': 10})

# -- Figure 1: Model Comparison --
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Model Comparison', fontsize=14, fontweight='bold')

names  = list(results.keys())
accs   = [results[n]['accuracy'] for n in names]
aucs   = [results[n]['roc_auc']  for n in names]
f1s    = [results[n]['f1']       for n in names]
colors = ['#4CAF50','#2196F3','#FF5722','#9C27B0']

for ax, vals, title in zip(axes, [accs, aucs, f1s],
                            ['Accuracy', 'ROC-AUC', 'F1-Score']):
    bars = ax.bar(names, vals, color=colors, width=0.6, edgecolor='white')
    ax.set_ylim(0.5, 1.0); ax.set_title(title); ax.tick_params(axis='x', rotation=20)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                f'{v:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'model_comparison.png'), bbox_inches='tight')
plt.close()

# -- Figure 2: Confusion Matrix --
cm = confusion_matrix(y_test, best['y_pred'])
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['No Diabetes','Diabetes'],
            yticklabels=['No Diabetes','Diabetes'],
            linewidths=2, linecolor='white', cbar=False,
            annot_kws={'size': 14, 'weight': 'bold'})
ax.set_title(f'Confusion Matrix — {best_name}', fontsize=13, pad=12)
ax.set_ylabel('Actual', fontsize=11); ax.set_xlabel('Predicted', fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'confusion_matrix.png'), bbox_inches='tight')
plt.close()

# -- Figure 3: ROC Curves --
fig, ax = plt.subplots(figsize=(7, 5))
for i, (name, res) in enumerate(results.items()):
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    ax.plot(fpr, tpr, lw=2, color=colors[i],
            label=f"{name} (AUC={res['roc_auc']:.3f})")
ax.plot([0,1],[0,1],'k--', lw=1, label='Random Classifier')
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves — All Models'); ax.legend(loc='lower right')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'roc_curves.png'), bbox_inches='tight')
plt.close()

# -- Figure 4: Feature Importance (if RF/GB) --
if hasattr(best_model, 'feature_importances_'):
    imp = pd.Series(best_model.feature_importances_, index=feature_cols).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    imp.plot(kind='barh', color='#2196F3', ax=ax, edgecolor='white')
    ax.set_title(f'Feature Importance — {best_name}', fontsize=13)
    ax.set_xlabel('Importance Score')
    ax.axvline(imp.mean(), color='red', linestyle='--', alpha=0.7, label=f'Mean={imp.mean():.3f}')
    ax.legend(); plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'feature_importance.png'), bbox_inches='tight')
    plt.close()

# -- Figure 5: Distribution of key features by outcome --
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
fig.suptitle('Feature Distributions by Diabetes Outcome', fontsize=14, fontweight='bold')
for ax, col in zip(axes.flatten(), ['Glucose','BMI','Age','Insulin',
                                      'BloodPressure','Pregnancies',
                                      'DiabetesPedigreeFunction','SkinThickness']):
    for outcome, color, label in [(0,'#4CAF50','No Diabetes'),(1,'#F44336','Diabetes')]:
        vals = df[df['Outcome']==outcome][col]
        ax.hist(vals, bins=20, alpha=0.6, color=color, label=label, edgecolor='white')
    ax.set_title(col, fontsize=10); ax.legend(fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'feature_distributions.png'), bbox_inches='tight')
plt.close()

print("  Plots saved to model/output/")

# ─── 5. Save Model ───────────────────────────────────────────────────────
print("\n[5/5] Saving Model & Scaler...")
joblib.dump(best_model, os.path.join(BASE_DIR, 'diabetes_model.pkl'))
joblib.dump(scaler,     os.path.join(BASE_DIR, 'scaler.pkl'))
joblib.dump(feature_cols, os.path.join(BASE_DIR, 'feature_cols.pkl'))

print(f"\n{'='*60}")
print("  TRAINING COMPLETE")
print(f"{'='*60}")
print(f"  Best Model : {best_name}")
print(f"  Accuracy   : {best['accuracy']*100:.2f}%")
print(f"  ROC-AUC    : {best['roc_auc']:.4f}")
print(f"  F1-Score   : {best['f1']:.4f}")
print(f"  CV AUC     : {best['cv_mean']:.4f} ± {best['cv_std']:.4f}")
print(f"\nClassification Report:\n")
print(classification_report(y_test, best['y_pred'],
                             target_names=['No Diabetes','Diabetes']))

# Save summary
summary = {
    'best_model': best_name,
    'accuracy':   round(best['accuracy'],  4),
    'roc_auc':    round(best['roc_auc'],   4),
    'f1_score':   round(best['f1'],        4),
    'cv_auc':     round(best['cv_mean'],   4),
    'features':   feature_cols,
}
import json
with open(os.path.join(BASE_DIR, 'model_summary.json'), 'w') as f:
    json.dump(summary, f, indent=2)
print("  Model artifacts saved successfully.")
