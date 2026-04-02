import os
import sys
os.environ['PYTHONIOENCODING'] = 'utf-8'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')
import warnings; warnings.filterwarnings('ignore')
import pandas as pd
import time

from comprehensive_balancer_analysis import (test_all_balancers_comprehensive,
                                              posthoc_holm_bonferroni_analysis)

# Dataset IDs (from opt.py DataLoaderFactory)
# 1=WDBC, 2=Diabetes, 3=Stroke, 4=Kidney, 5=WPBC, 6=Framingham, 7=Z-Alizadeh
DATASETS = [1, 2, 3, 4, 5, 6, 7]

# Balancers:
# 1=SMOTE, 7=Borderline-SMOTE, 9=SMOTE+Tomek
# 10=CTGAN, 11=TVAE, 12=CopulaGAN, 13=MLP-GAN
# 5=LSTM-GAN, 6=GRU-GAN
BALANCERS = [1, 7, 9, 10, 11, 12, 13, 5, 6]

all_results = []
os.makedirs('./gan_results/all_datasets', exist_ok=True)

for ds_id in DATASETS:
    print(f"\n{'#'*70}")
    print(f"# DATASET {ds_id}")
    print(f"{'#'*70}")
    try:
        df = test_all_balancers_comprehensive(
            dataset_id=ds_id,
            balancer_ids=BALANCERS,
            save_dir=f'./gan_results/all_datasets/ds{ds_id}'
        )
        if df is not None and len(df) > 0:
            df['dataset_id'] = ds_id
            all_results.append(df)
            print(f"\n=== Dataset {ds_id} tamamlandi ===")
    except Exception as e:
        print(f"Dataset {ds_id} HATA: {e}")
        import traceback; traceback.print_exc()

# Merge all results
if all_results:
    final_df = pd.concat(all_results, ignore_index=True)
    final_df.to_csv('./gan_results/ALL_DATASETS_COMPARISON.csv', index=False)
    print(f"\n\n{'='*70}")
    print("TUM DATASET SONUCLARI KAYDEDILDI: gan_results/ALL_DATASETS_COMPARISON.csv")
    print(f"{'='*70}")
    print(final_df[['dataset_id','balancer_name','overall_quality',
                     'ks_similarity','correlation_preservation',
                     'statistical_similarity','mmd_score',
                     'intra_diversity_ratio','coverage_rate',
                     'recall','precision',
                     'execution_time','optuna_search_time','final_training_time']].to_string(index=False))

    # Post-hoc pairwise analiz — Holm-Bonferroni düzeltmesi
    print("\n\nPost-hoc istatistiksel analiz başlatılıyor...")
    posthoc_holm_bonferroni_analysis(
        df=final_df,
        metrics=['overall_quality', 'ks_similarity', 'coverage_rate',
                 'mmd_score', 'intra_diversity_ratio'],
        save_dir='./gan_results',
        alpha=0.05
    )
