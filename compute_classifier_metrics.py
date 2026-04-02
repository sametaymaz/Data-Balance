"""
Compute sensitivity, specificity, AUC and F1 for every balancer x dataset
using 5-fold stratified CV with Logistic Regression.
Outputs:
  gan_results/classifier_metrics.csv
  gan_results/classifier_metrics_table.png   (publication table)
  gan_results/classifier_metrics_bars.png    (grouped bar chart)
"""
import os, sys, warnings
os.environ['PYTHONIOENCODING'] = 'utf-8'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (recall_score, roc_auc_score, f1_score,
                             precision_score, confusion_matrix)

from opt import MLPipelineConfig, MLPipelineRunner, DataBalancerFactory

# ── Configuration ──────────────────────────────────────────────────────────────
DATASETS  = [1, 2, 3, 4, 5, 6, 7]
DS_NAMES  = {1:'WDBC', 2:'Diabetes', 3:'Stroke', 4:'Kidney',
             5:'WPBC', 6:'Framingham', 7:'Z-Alizadeh'}
BALANCERS = [1, 7, 9, 10, 11, 12, 13, 5, 6]
BAL_NAMES = {1:'SMOTE', 7:'Borderline-SMOTE', 9:'SMOTE+Tomek',
             10:'CTGAN', 11:'TVAE', 12:'CopulaGAN', 13:'MLP-GAN',
             5:'LSTM-GAN', 6:'GRU-GAN'}
N_FOLDS   = 5
OUT_DIR   = './gan_results'
os.makedirs(OUT_DIR, exist_ok=True)

# ── Helper ─────────────────────────────────────────────────────────────────────
def cv_metrics(X_bal, y_bal, minority_class, n_folds=5):
    """5-fold CV -> mean sensitivity, specificity, AUC, F1, precision."""
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X_bal)
    clf = LogisticRegression(max_iter=500, random_state=42, n_jobs=1)
    cv  = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    majority_class = 1 - minority_class   # works for binary 0/1

    sens_list, spec_list, auc_list, f1_list, prec_list = [], [], [], [], []

    for tr_idx, te_idx in cv.split(X_s, y_bal):
        X_tr, X_te = X_s[tr_idx], X_s[te_idx]
        y_tr, y_te = y_bal[tr_idx], y_bal[te_idx]

        # Only balance in training fold — test stays imbalanced (real data only)
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_te)

        # AUC — use decision_function if available, else predict_proba
        try:
            y_score = clf.predict_proba(X_te)[:, 1]
            auc = roc_auc_score(y_te, y_score)
        except Exception:
            auc = float('nan')

        # Sensitivity = minority-class recall
        sens = recall_score(y_te, y_pred, pos_label=int(minority_class),
                            zero_division=0)
        # Specificity = majority-class recall
        spec = recall_score(y_te, y_pred, pos_label=int(majority_class),
                            zero_division=0)
        f1   = f1_score(y_te, y_pred, average='weighted', zero_division=0)
        prec = precision_score(y_te, y_pred, pos_label=int(minority_class),
                               zero_division=0)

        sens_list.append(sens); spec_list.append(spec)
        auc_list.append(auc);   f1_list.append(f1)
        prec_list.append(prec)

    return {
        'sensitivity': float(np.mean(sens_list)),
        'specificity': float(np.mean(spec_list)),
        'auc':         float(np.nanmean(auc_list)),
        'f1_weighted': float(np.mean(f1_list)),
        'precision':   float(np.mean(prec_list)),
    }

# ── Main evaluation loop ───────────────────────────────────────────────────────
rows = []
for ds_id in DATASETS:
    ds_name = DS_NAMES[ds_id]
    print(f"\n{'='*60}")
    print(f"DATASET {ds_id}: {ds_name}")
    print(f"{'='*60}")

    for bal_id in BALANCERS:
        bal_name = BAL_NAMES.get(bal_id, f'Bal_{bal_id}')
        print(f"  [{bal_name}] ... ", end='', flush=True)
        try:
            config = MLPipelineConfig()
            config.DATASET_ID       = ds_id
            config.BALANCING_METHOD = bal_id
            config.MODELS_TO_COMPARE = ['lr']
            config.VERBOSE          = False
            config.SHOW_PLOTS       = False
            config.TLBO_ITERATIONS  = 20

            runner = MLPipelineRunner(config)
            runner.step_1_load_data()
            runner.step_2_feature_selection()

            y_before = (runner.y_selected
                        if hasattr(runner, 'y_selected')
                        else runner.y_original.copy())
            minority_class = int(np.argmin(np.bincount(y_before.astype(int))))

            runner.step_3_data_balancing()
            X_bal = runner.X_balanced
            y_bal = runner.y_balanced

            if len(X_bal) <= len(runner.X_selected):
                print("SKIP (no oversampling)")
                continue

            m = cv_metrics(X_bal, y_bal, minority_class, N_FOLDS)
            m.update({'dataset_id': ds_id, 'dataset_name': ds_name,
                      'balancer_id': bal_id, 'balancer_name': bal_name})
            rows.append(m)
            print(f"sens={m['sensitivity']:.3f}  spec={m['specificity']:.3f}  "
                  f"auc={m['auc']:.3f}  f1={m['f1_weighted']:.3f}")

        except Exception as e:
            print(f"ERROR: {e}")

# ── Save CSV ───────────────────────────────────────────────────────────────────
df = pd.DataFrame(rows)
csv_path = f'{OUT_DIR}/classifier_metrics.csv'
df.to_csv(csv_path, index=False)
print(f"\nSaved: {csv_path}")

if df.empty:
    print("No results — exiting.")
    sys.exit(0)

# ── Compute dataset-averaged metrics per balancer ─────────────────────────────
METRICS = ['sensitivity', 'specificity', 'auc', 'f1_weighted']
MLABELS = ['Sensitivity', 'Specificity', 'AUC', 'F1-score']

bal_order = [BAL_NAMES[b] for b in BALANCERS if BAL_NAMES[b] in df['balancer_name'].values]
avg = (df.groupby('balancer_name')[METRICS]
         .mean()
         .reindex(bal_order)
         .reset_index())
avg_std = (df.groupby('balancer_name')[METRICS]
             .std()
             .reindex(bal_order)
             .reset_index())

# ── Figure 1: Grouped Bar Chart ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(16, 6))
n_bal = len(avg)
n_met = len(METRICS)
x     = np.arange(n_bal)
w     = 0.18
colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63']

for mi, (metric, label, color) in enumerate(zip(METRICS, MLABELS, colors)):
    offset = (mi - n_met / 2 + 0.5) * w
    vals = avg[metric].values
    errs = avg_std[metric].fillna(0).values
    bars = ax.bar(x + offset, vals, w, label=label, color=color,
                  alpha=0.85, yerr=errs, capsize=3, error_kw={'elinewidth':1})

ax.set_xticks(x)
ax.set_xticklabels(avg['balancer_name'], rotation=30, ha='right', fontsize=9)
ax.set_ylabel('Mean Score (across datasets)', fontsize=10)
ax.set_ylim(0, 1.08)
ax.set_title('Classification Performance by Balancing Method\n'
             '(Mean ± SD across 7 datasets, 5-fold CV, Logistic Regression)',
             fontsize=11, fontweight='bold')
ax.legend(fontsize=9, loc='lower right')
ax.axhline(0.5, color='grey', ls='--', lw=0.8, alpha=0.5)
ax.grid(axis='y', alpha=0.3)

# Annotate best per metric
for mi, (metric, color) in enumerate(zip(METRICS, colors)):
    best_idx = avg[metric].idxmax()
    best_val = avg[metric].max()
    offset   = (mi - n_met / 2 + 0.5) * w
    ax.annotate('*', xy=(best_idx + offset, best_val + 0.02),
                ha='center', fontsize=11, color=color, fontweight='bold')

note = ('* = best per metric across balancers\n'
        'Sensitivity = minority-class recall; Specificity = majority-class recall')
fig.text(0.5, -0.04, note, ha='center', fontsize=8, style='italic',
         color='dimgray')
plt.tight_layout()
bar_path = f'{OUT_DIR}/classifier_metrics_bars.png'
plt.savefig(bar_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {bar_path}")

# ── Figure 2: Heatmap Table ───────────────────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(10, max(5, n_bal * 0.55 + 1.5)))
table_data = avg[METRICS].values
cmap = LinearSegmentedColormap.from_list('wg', ['#fff3e0', '#1b5e20'])
im = ax2.imshow(table_data, cmap=cmap, vmin=0.5, vmax=1.0, aspect='auto')

ax2.set_xticks(range(n_met))
ax2.set_xticklabels(MLABELS, fontsize=10, fontweight='bold')
ax2.set_yticks(range(n_bal))
ax2.set_yticklabels(avg['balancer_name'], fontsize=9)
plt.colorbar(im, ax=ax2, label='Mean Score', shrink=0.7)

for i in range(n_bal):
    for j in range(n_met):
        val = table_data[i, j]
        std_val = avg_std[METRICS[j]].iloc[i]
        std_val = 0.0 if pd.isna(std_val) else std_val
        txt = f"{val:.3f}\n±{std_val:.3f}"
        ax2.text(j, i, txt, ha='center', va='center', fontsize=7.5,
                 color='white' if val > 0.80 else 'black')

ax2.set_title('Mean Classification Metrics by Balancing Method\n'
              '(7 datasets × 5-fold CV, Logistic Regression)',
              fontsize=11, fontweight='bold')

caption = ('Table note: Values are mean ± SD across 7 benchmark medical datasets under '
           'stratified 5-fold cross-validation.\nSensitivity = minority-class recall '
           '(disease detection rate); Specificity = majority-class recall (healthy '
           'identification rate).\nAUC = area under the ROC curve; F1 = weighted '
           'F1-score. All metrics computed on real held-out test folds (test sets '
           'remain imbalanced).')
fig2.text(0.5, -0.04, caption, ha='center', fontsize=7.5, style='italic',
          color='dimgray', wrap=True)
plt.tight_layout()
tbl_path = f'{OUT_DIR}/classifier_metrics_table.png'
plt.savefig(tbl_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {tbl_path}")

# ── Console summary ────────────────────────────────────────────────────────────
print(f"\n{'='*80}")
print("MEAN CLASSIFIER METRICS (across all datasets)")
print(f"{'='*80}")
print(avg[['balancer_name'] + METRICS].to_string(index=False, float_format='%.4f'))
print(f"{'='*80}")
