"""
Generate Supplementary Statistical Tables for Comment 25 (Reviewer request).

Produces:
  supplementary_statistical_tables.docx

Content:
  Table S1  — Mean F1 ± SD for all 10 methods × 7 datasets (variance across runs)
  Tables S2–S8 — Per-dataset pairwise comparisons (45 pairs each):
                  Method A / Method B / ΔF1 / 95% CI / W / p_raw / p_Holm /
                  Cohen's d / Interpretation

Data sources:
  statistical_comparisons JSON  → Wilcoxon W, p_raw, Cohen's d, mean_diff
  enhanced_ml_pipeline_detailed → F1_mean, F1_std per best model
"""
import sys, io, json, math
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from statsmodels.stats.multitest import multipletests
from docx import Document
from docx.shared import Pt, RGBColor, Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# ── Paths ──────────────────────────────────────────────────────────────────────
JSON_PATH    = ('ml_pipeline_results/session_20250617_104650/'
                'Hangileri/statistical_comparisons_20250617_123519.json')
DETAIL_PATH  = ('ml_pipeline_results/session_20250617_104650/'
                'Hangileri/enhanced_ml_pipeline_detailed_20250617_123519.csv')
OUT_PATH     = 'supplementary_statistical_tables.docx'

N_FOLDS = 5
T_CRIT  = sp_stats.t.ppf(0.975, df=N_FOLDS - 1)   # ~2.776 for n=5

DATASETS = [
    'Wisconsin Diagnostic Breast Cancer (WDBC)',
    'Diabetes',
    'Stroke',
    'Kidney Disease',
    'Wisconsin Prognostic Breast Cancer (WPBC)',
    'Z-Alizadeh Sani',
    'Framingham',
]
DS_SHORT = {
    'Wisconsin Diagnostic Breast Cancer (WDBC)': 'WDBC',
    'Diabetes':                                   'Diabetes',
    'Stroke':                                     'Stroke',
    'Kidney Disease':                             'Kidney',
    'Wisconsin Prognostic Breast Cancer (WPBC)':  'WPBC',
    'Z-Alizadeh Sani':                            'Z-Alizadeh',
    'Framingham':                                 'Framingham',
}
METHODS = [
    'LSTM-GAN', 'GRU-GAN', 'Cubic Interpolation', 'Quadratic Interpolation',
    'SMOTE', 'Borderline SMOTE', 'ADASYN', 'SMOTE + Tomek Links',
    'Tomek Links (Undersampling)', 'No Balancing',
]

# ── Load data ──────────────────────────────────────────────────────────────────
with open(JSON_PATH) as f:
    stat_data = json.load(f)

detail_df = pd.read_csv(DETAIL_PATH)
best_df = detail_df[detail_df['Is_Best_Model'] == True][
    ['Dataset', 'Balancer', 'f1_score_mean', 'f1_score_std']].copy()
best_df = best_df.set_index(['Dataset', 'Balancer'])

# ── Helper: lookup F1 mean/std ─────────────────────────────────────────────────
def get_f1(dataset, balancer):
    try:
        row = best_df.loc[(dataset, balancer)]
        return float(row['f1_score_mean']), float(row['f1_score_std'])
    except KeyError:
        return None, None

# ── Build flat records with Holm correction applied within each dataset ────────
records = []   # will hold one dict per pairwise comparison

for ds in DATASETS:
    pairs = stat_data.get(ds, {})
    pair_records = []
    for pair_key, metrics in pairs.items():
        f1 = metrics.get('f1_score', {})
        if not f1:
            continue
        method_a, method_b = pair_key.split('_vs_', 1)
        mean_a, std_a = get_f1(ds, method_a)
        mean_b, std_b = get_f1(ds, method_b)

        # 95% CI for mean difference (conservative: assumes independence across folds)
        # sd_diff ≤ sqrt(s_a² + s_b²); SE_diff = sd_diff / sqrt(n)
        if std_a is not None and std_b is not None:
            se_diff = math.sqrt((std_a**2 + std_b**2) / N_FOLDS)
            ci_half = T_CRIT * se_diff
            ci_lo   = f1['mean_diff'] - ci_half
            ci_hi   = f1['mean_diff'] + ci_half
        else:
            ci_lo = ci_hi = float('nan')

        pair_records.append({
            'dataset':    ds,
            'method_a':   method_a,
            'method_b':   method_b,
            'mean_a':     f1['mean1'],
            'mean_b':     f1['mean2'],
            'mean_diff':  f1['mean_diff'],   # mean_a - mean_b
            'ci_lo':      ci_lo,
            'ci_hi':      ci_hi,
            'W':          f1['statistic'],
            'p_raw':      f1['p_value'],
            'cohens_d':   f1['effect_size'],
            'winner':     f1['winner'],
            'std_a':      std_a if std_a else float('nan'),
            'std_b':      std_b if std_b else float('nan'),
        })

    # Holm-Bonferroni correction within dataset
    p_vals = [r['p_raw'] for r in pair_records]
    if p_vals:
        reject, p_corr, _, _ = multipletests(p_vals, method='holm')
        for rec, pc, rej in zip(pair_records, p_corr, reject):
            rec['p_holm'] = pc
            rec['sig_holm'] = rej
    records.extend(pair_records)

df_all = pd.DataFrame(records)

# Global Bonferroni threshold (315 tests, α=0.05)
GLOBAL_BONFERRONI_ALPHA = 0.05 / 315   # ≈ 0.000159

def effect_label(d):
    ad = abs(d)
    if ad < 0.2:   return 'negligible'
    elif ad < 0.5: return 'small'
    elif ad < 0.8: return 'medium'
    else:          return 'large'

# ── Document setup ─────────────────────────────────────────────────────────────
doc = Document()

# Narrow margins
for section in doc.sections:
    section.top_margin    = Cm(1.8)
    section.bottom_margin = Cm(1.8)
    section.left_margin   = Cm(1.5)
    section.right_margin  = Cm(1.5)

def h1(text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(13)
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after  = Pt(4)

def h2(text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(11)
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after  = Pt(2)

def body(text):
    p = doc.add_paragraph(text)
    p.runs[0].font.size = Pt(9)
    p.paragraph_format.space_after = Pt(4)

def set_cell_bg(cell, hex_color):
    """Set cell background color."""
    tc   = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd  = OxmlElement('w:shd')
    shd.set(qn('w:val'),   'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'),  hex_color)
    tcPr.append(shd)

def set_col_width(table, col_idx, width_cm):
    for row in table.rows:
        row.cells[col_idx].width = Cm(width_cm)

# ── Title & notes ──────────────────────────────────────────────────────────────
h1('Supplementary Material \u2014 Complete Pairwise Statistical Comparison Tables')

body(
    'This supplementary file accompanies the manuscript \u201cFrom Linear to Nonlinear: '
    'A New Generation of Data Balancing Techniques for Medical AI.\u201d It provides '
    'complete pairwise method comparison statistics for all seven benchmark datasets, '
    'generated in response to Reviewer Comment\u00a025.'
)

body(
    'Statistical test. Two-sided paired Wilcoxon signed-rank test on fold-level '
    'F1-score differences (n\u00a0=\u00a05 cross-validation folds). With n\u00a0=\u00a05, '
    'the minimum achievable exact two-sided p-value is 0.0625; values below this '
    'threshold were produced by a normal approximation and should be treated as '
    'descriptive indicators of fold-level consistency rather than formal inferential '
    'significance probabilities (see main text, Section\u00a03.1).'
)

body(
    'Multiple-comparison correction. Holm\u2013Bonferroni correction applied within '
    'each dataset (45 pairwise tests per dataset). Global Bonferroni threshold across '
    'all 315 tests: \u03b1\u2032\u00a0=\u00a00.05/315\u00a0\u2248\u00a00.000159. '
    'Corrected p-values marked with \u2020 exceed \u03b1\u00a0=\u00a00.05 after '
    'Holm correction; those without marker are below corrected threshold.'
)

body(
    'Effect size. Cohen\u2019s\u00a0d computed as the standardised mean difference '
    'of fold-level F1 scores: d\u00a0=\u00a0\u03bcA\u00a0\u2212\u00a0\u03bcB\u00a0/'
    '\u00a0SD_pooled. Thresholds: |d|\u00a0<\u00a00.2 negligible, 0.2\u20130.5 small, '
    '0.5\u20130.8 medium, >\u00a00.8 large.'
)

body(
    '95\u00a0% CI. 95\u00a0% confidence interval for the mean F1 difference '
    '(\u03bcA\u00a0\u2212\u00a0\u03bcB) computed as: mean_diff\u00a0\u00b1\u00a0'
    't(0.025,\u00a04)\u00a0\u00d7\u00a0\u221a[(s\u00b2_A\u00a0+\u00a0s\u00b2_B)/5]. '
    'This is conservative (assumes independence of fold scores across methods); '
    'the true paired CI would be narrower if fold-level differences had positive '
    'correlation.'
)

body(
    'Variance across runs. Table\u00a0S1 reports F1\u00a0mean\u00a0\u00b1\u00a0SD '
    '(standard deviation across 5 folds) for every method\u2013dataset combination, '
    'providing a direct measure of within-method variability.'
)

doc.add_paragraph()

# ══════════════════════════════════════════════════════════════════════════════
# TABLE S1 — Mean F1 ± SD summary
# ══════════════════════════════════════════════════════════════════════════════
h1('Table\u00a0S1. F1-Score Summary: Mean \u00b1 SD Across 5 Cross-Validation Folds')
body(
    'Each cell shows mean\u00a0F1\u00a0\u00b1\u00a0SD. Bold = highest F1 in that '
    'column (dataset). SD is the standard deviation of F1 across the 5 folds, '
    'reflecting within-method variability. Best model per method\u2013dataset '
    'pair selected by highest mean F1 across KNN, SVM, and Logistic Regression.'
)

ds_short_list = [DS_SHORT[d] for d in DATASETS]
tS1 = doc.add_table(rows=1 + len(METHODS), cols=1 + len(DATASETS))
tS1.style = 'Table Grid'

# Header row
hdr = tS1.rows[0].cells
hdr[0].text = 'Method'
for j, ds in enumerate(DATASETS):
    hdr[j + 1].text = DS_SHORT[ds]
for cell in hdr:
    cell.paragraphs[0].runs[0].bold = True
    cell.paragraphs[0].runs[0].font.size = Pt(8)
    cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_cell_bg(cell, 'D9D9D9')

# Best F1 per dataset for bold formatting
best_per_ds = {}
for ds in DATASETS:
    vals = []
    for m in METHODS:
        mn, _ = get_f1(ds, m)
        if mn is not None:
            vals.append(mn)
    best_per_ds[ds] = max(vals) if vals else 0

for i, method in enumerate(METHODS):
    row_cells = tS1.rows[i + 1].cells
    row_cells[0].text = method
    row_cells[0].paragraphs[0].runs[0].font.size = Pt(8)
    for j, ds in enumerate(DATASETS):
        mn, sd = get_f1(ds, method)
        if mn is not None:
            cell_text = f'{mn:.3f} \u00b1 {sd:.3f}'
            is_best = abs(mn - best_per_ds[ds]) < 1e-6
        else:
            cell_text = '—'
            is_best = False
        c = row_cells[j + 1]
        c.text = ''
        run = c.paragraphs[0].add_run(cell_text)
        run.font.size = Pt(8)
        run.bold = is_best
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_paragraph()

# ══════════════════════════════════════════════════════════════════════════════
# TABLES S2–S8 — Pairwise comparisons per dataset
# ══════════════════════════════════════════════════════════════════════════════
PAIR_COLS = [
    'Method A', 'Method B', '\u0394F1\n(A\u2212B)',
    '95\u00a0% CI', 'W', 'p (raw)', 'p (Holm)',
    'Cohen\u2019s\nd', 'Effect\nsize', 'Winner'
]
COL_WIDTHS_CM = [3.2, 3.2, 1.5, 2.4, 0.8, 1.4, 1.4, 1.2, 1.4, 2.2]

for t_num, ds in enumerate(DATASETS, start=2):
    h1(f'Table\u00a0S{t_num}. Pairwise F1-Score Comparisons \u2014 {DS_SHORT[ds]}')

    # Brief dataset info line
    ds_rows = df_all[df_all['dataset'] == ds]
    body(f'Dataset: {ds}. Number of pairwise comparisons: {len(ds_rows)}. '
         f'Global Bonferroni threshold: \u03b1\u2032\u00a0\u2248\u00a00.000159. '
         f'Holm\u2013Bonferroni correction applied within this dataset (45 tests).')

    tbl = doc.add_table(rows=1 + len(ds_rows), cols=len(PAIR_COLS))
    tbl.style = 'Table Grid'

    # Header
    for j, h in enumerate(PAIR_COLS):
        c = tbl.rows[0].cells[j]
        c.text = h
        run = c.paragraphs[0].runs[0]
        run.bold = True
        run.font.size = Pt(7)
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_cell_bg(c, 'D9D9D9')

    # Sort by |mean_diff| descending (biggest effects first)
    ds_rows_sorted = ds_rows.reindex(
        ds_rows['mean_diff'].abs().sort_values(ascending=False).index
    )

    for row_i, (_, rec) in enumerate(ds_rows_sorted.iterrows()):
        row_cells = tbl.rows[row_i + 1].cells

        p_holm = rec['p_holm']
        sig_marker = '' if rec['sig_holm'] else '\u2020'
        global_sig = '*' if rec['p_raw'] < GLOBAL_BONFERRONI_ALPHA else ''

        ci_str = f'[{rec["ci_lo"]:+.3f},\u00a0{rec["ci_hi"]:+.3f}]'
        d_val  = rec['cohens_d']
        elabel = effect_label(d_val)

        # Highlight rows where proposed method wins with large effect
        proposed = {'LSTM-GAN', 'GRU-GAN', 'Cubic Interpolation', 'Quadratic Interpolation'}
        winner   = rec['winner']
        fill_color = 'FFFFFF'
        if winner in proposed and abs(d_val) >= 0.8:
            fill_color = 'E2EFDA'   # light green — proposed method large-effect win
        elif winner not in proposed and abs(d_val) >= 0.8:
            fill_color = 'FCE4D6'   # light orange — baseline large-effect win

        vals = [
            rec['method_a'],
            rec['method_b'],
            f'{rec["mean_diff"]:+.4f}',
            ci_str,
            f'{int(rec["W"])}',
            f'{rec["p_raw"]:.4f}{global_sig}',
            f'{p_holm:.4f}{sig_marker}',
            f'{d_val:.3f}',
            elabel,
            winner,
        ]
        aligns = [
            WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT,
        ]

        for j, (val, align) in enumerate(zip(vals, aligns)):
            c = row_cells[j]
            c.text = val
            run = c.paragraphs[0].runs[0]
            run.font.size = Pt(7)
            c.paragraphs[0].alignment = align
            if fill_color != 'FFFFFF':
                set_cell_bg(c, fill_color)

    # Set column widths
    for j, w in enumerate(COL_WIDTHS_CM):
        for row in tbl.rows:
            row.cells[j].width = Cm(w)

    doc.add_paragraph()
    body(
        f'\u2020 Not significant after Holm\u2013Bonferroni correction. '
        f'* Significant at global Bonferroni threshold (\u03b1\u2032\u00a0=\u00a00.000159). '
        f'Green shading: proposed method wins with large effect (|d|\u00a0>\u00a00.8). '
        f'Orange shading: baseline wins with large effect.'
    )
    doc.add_paragraph()

# ── Final methodological note ─────────────────────────────────────────────────
h2('Methodological Note on n\u00a0=\u00a05 Limitations')
body(
    'The paired Wilcoxon signed-rank test at n\u00a0=\u00a05 operates under severe '
    'power constraints. The null distribution is discrete: the possible exact '
    'two-sided p-values are 1, 0.625, 0.375, 0.125, and 0.0625. The value 0.0625 '
    'is achieved only when all five fold differences are in the same direction and '
    'non-zero. p-values below 0.0625 reported in this table were produced by the '
    'asymptotic normal approximation with continuity correction (scipy.stats.'
    'wilcoxon default), which is not reliable at n\u00a0=\u00a05 due to the '
    'discrete null distribution and its granularity. Accordingly, all p-values in '
    'these tables should be interpreted as descriptive consistency scores\u2014lower '
    'values indicate that fold-level differences were more uniformly aligned in one '
    'direction\u2014rather than as formal inferential significance probabilities. '
    'The preferred future remedy is repeated stratified cross-validation '
    '(e.g., 5\u00d75 or 10\u00d710 repeated CV) which would yield n\u00a0\u2265\u00a025 '
    'observations, making exact Wilcoxon testing reliable and effect-size estimates '
    'stable.'
)

# ── Save ──────────────────────────────────────────────────────────────────────
doc.save(OUT_PATH)
print(f'Saved: {OUT_PATH}')

# ── Console summary ───────────────────────────────────────────────────────────
print(f'\nTotal pairwise comparisons: {len(df_all)}')
sig_holm = df_all['sig_holm'].sum()
global_sig = (df_all['p_raw'] < GLOBAL_BONFERRONI_ALPHA).sum()
print(f'Significant after Holm correction (within-dataset): {sig_holm}')
print(f'Significant at global Bonferroni (alpha=0.000159): {global_sig}')
print(f'\nLarge-effect wins (|d|>0.8) per method category:')
df_all['proposed'] = df_all['winner'].isin(
    ['LSTM-GAN', 'GRU-GAN', 'Cubic Interpolation', 'Quadratic Interpolation'])
large = df_all[df_all['cohens_d'].abs() > 0.8]
print(f'  Proposed method wins: {large["proposed"].sum()}')
print(f'  Baseline wins:        {(~large["proposed"]).sum()}')
print()
# Show which pairs are globally significant
glob_sig_rows = df_all[df_all['p_raw'] < GLOBAL_BONFERRONI_ALPHA][
    ['dataset','method_a','method_b','mean_diff','p_raw','p_holm','cohens_d']
].sort_values('p_raw')
print('Globally significant pairs:')
print(glob_sig_rows.to_string(index=False))
