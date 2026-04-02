"""
KAPSAMLI BALANCER ANALİZ SİSTEMİ - v2.0
Tüm balancer'lar için KS test + İstatistiksel analiz + Görselleştirme
GAN'lar (LSTM-GAN, GRU-GAN) DAHİL!

Desteklenen Balancer'lar:
0: ADASYN
1: SMOTE
2: Quadratic Interpolation
3: Cubic Interpolation
4: No Balancing
5: LSTM-GAN ⚡
6: GRU-GAN ⚡
7: Borderline SMOTE
8: Tomek Links
9: SMOTE + Tomek Links
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ks_2samp, pearsonr, spearmanr, skew, kurtosis
from scipy.spatial.distance import euclidean, cosine
from sklearn.metrics.pairwise import rbf_kernel, euclidean_distances
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
import warnings
import time

try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False

warnings.filterwarnings('ignore')

# Kopyala tüm ComprehensiveSyntheticDataAnalyzer sınıfını buraya
# (Önceki dosyadaki gibi, değişiklik yok)

class ComprehensiveSyntheticDataAnalyzer:
    """
    Sentetik veri kalitesi için kapsamlı analiz
    """

    def __init__(self):
        self.results = {}
        self.original_data = None
        self.synthetic_data = None
        self.feature_names = None

    def analyze(self, original_data, synthetic_data, feature_names=None):
        """Tam kapsamlı analiz"""
        self.original_data = original_data
        self.synthetic_data = synthetic_data

        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(original_data.shape[1])]
        self.feature_names = feature_names

        print(f"\n{'='*80}")
        print(f"🔬 KAPSAMLI SENTETİK VERİ ANALİZİ")
        print(f"{'='*80}")
        print(f"Orijinal: {original_data.shape} | Sentetik: {synthetic_data.shape}")
        print(f"{'='*80}\n")

        results = {}

        # 1. KS Test
        print("📊 1. KS TEST - Dağılım Benzerliği")
        print("-" * 80)
        results['ks_test'] = self._ks_test_analysis()

        # 2. Correlation
        print("\n📊 2. KORELASYON KORUMA ANALİZİ")
        print("-" * 80)
        results['correlation'] = self._correlation_analysis()

        # 3. Statistics
        print("\n📊 3. İSTATİSTİKSEL ÖLÇÜMLER")
        print("-" * 80)
        results['statistics'] = self._statistical_measures()

        # 4. Feature-wise
        print("\n📊 4. ÖZELLİK BAZLI KARŞILAŞTIRMA")
        print("-" * 80)
        results['feature_comparison'] = self._feature_wise_comparison()

        # 5. MMD
        print("\n📊 5. MAXIMUM MEAN DISCREPANCY (MMD)")
        print("-" * 80)
        results['mmd'] = self._mmd_analysis()

        # 6. Intra-class Diversity
        print("\n📊 6. INTRA-CLASS ÇEŞİTLİLİK ANALİZİ")
        print("-" * 80)
        results['diversity'] = self._intra_diversity_analysis()

        # 7. Coverage
        print("\n📊 7. COVERAGE METRİĞİ")
        print("-" * 80)
        results['coverage'] = self._coverage_analysis()

        # 8. Overall
        results['overall_quality'] = self._calculate_overall_quality(results)

        print(f"\n{'='*80}")
        print(f"✅ GENEL KALİTE SKORU: {results['overall_quality']:.2f}%")
        print(f"   MMD: {results['mmd']['mmd_score']:.6f} (düşük = iyi)")
        print(f"   Intra-Diversity: {results['diversity']['synthetic_diversity']:.4f} | "
              f"Real: {results['diversity']['real_diversity']:.4f}")
        print(f"   Coverage: {results['coverage']['coverage_rate']*100:.1f}%")
        print(f"{'='*80}\n")

        self.results = results
        return results

    def _ks_test_analysis(self):
        """KS testi"""
        n_features = self.original_data.shape[1]
        ks_stats, p_values, similarities = [], [], []

        for i in range(n_features):
            ks_stat, p_value = ks_2samp(
                self.original_data[:, i],
                self.synthetic_data[:, i]
            )
            similarity = (1 - ks_stat) * 100
            ks_stats.append(ks_stat)
            p_values.append(p_value)
            similarities.append(similarity)

            status = "✅" if p_value > 0.05 else "❌"
            print(f"{self.feature_names[i]:20s} KS={ks_stat:.3f} p={p_value:.3f} "
                  f"Sim={similarity:.1f}% {status}")

        avg_sim = np.mean(similarities)
        n_similar = sum(1 for p in p_values if p > 0.05)
        print(f"\n📈 KS Özet: Ort.Benzerlik={avg_sim:.2f}% | Benzer={n_similar}/{n_features}")

        return {
            'ks_statistics': ks_stats,
            'p_values': p_values,
            'similarities': similarities,
            'avg_similarity': avg_sim,
            'n_similar': n_similar,
            'n_total': n_features
        }

    def _correlation_analysis(self):
        """Korelasyon analizi"""
        orig_corr = np.corrcoef(self.original_data.T)
        synth_corr = np.corrcoef(self.synthetic_data.T)

        n = orig_corr.shape[0]
        upper_tri_indices = np.triu_indices(n, k=1)

        orig_corr_values = orig_corr[upper_tri_indices]
        synth_corr_values = synth_corr[upper_tri_indices]

        if len(orig_corr_values) > 1:
            corr_correlation, _ = pearsonr(orig_corr_values, synth_corr_values)
            spearman_corr, _ = spearmanr(orig_corr_values, synth_corr_values)
        else:
            corr_correlation = 1.0
            spearman_corr = 1.0

        mean_abs_diff = np.mean(np.abs(orig_corr_values - synth_corr_values))
        correlation_preservation = (1 - mean_abs_diff) * 100

        print(f"Korelasyon Korelasyonu (Pearson): {corr_correlation:.4f}")
        print(f"Korelasyon Korelasyonu (Spearman): {spearman_corr:.4f}")
        print(f"Ortalama Mutlak Fark: {mean_abs_diff:.4f}")
        print(f"Korelasyon Koruma Skoru: {correlation_preservation:.2f}%")

        return {
            'pearson_corr_corr': corr_correlation,
            'spearman_corr_corr': spearman_corr,
            'mean_abs_diff': mean_abs_diff,
            'correlation_preservation_score': correlation_preservation,
            'original_corr_matrix': orig_corr,
            'synthetic_corr_matrix': synth_corr
        }

    def _statistical_measures(self):
        """İstatistiksel ölçümler"""
        n_features = self.original_data.shape[1]
        measures = {
            'mean_differences': [],
            'std_differences': [],
            'median_differences': [],
            'range_differences': [],
            'skewness_differences': [],
            'kurtosis_differences': []
        }

        for i in range(n_features):
            orig_feat = self.original_data[:, i]
            synth_feat = self.synthetic_data[:, i]

            mean_diff = abs(np.mean(orig_feat) - np.mean(synth_feat))
            mean_diff_norm = mean_diff / (np.std(orig_feat) + 1e-10)
            measures['mean_differences'].append(mean_diff_norm)

            std_diff = abs(np.std(orig_feat) - np.std(synth_feat))
            std_diff_norm = std_diff / (np.std(orig_feat) + 1e-10)
            measures['std_differences'].append(std_diff_norm)

            median_diff = abs(np.median(orig_feat) - np.median(synth_feat))
            median_diff_norm = median_diff / (np.std(orig_feat) + 1e-10)
            measures['median_differences'].append(median_diff_norm)

            orig_range = np.ptp(orig_feat)
            synth_range = np.ptp(synth_feat)
            range_diff = abs(orig_range - synth_range) / (orig_range + 1e-10)
            measures['range_differences'].append(range_diff)

            skew_diff = abs(skew(orig_feat) - skew(synth_feat))
            measures['skewness_differences'].append(skew_diff)

            kurt_diff = abs(kurtosis(orig_feat) - kurtosis(synth_feat))
            measures['kurtosis_differences'].append(kurt_diff)

        avg_mean_diff = np.mean(measures['mean_differences'])
        avg_std_diff = np.mean(measures['std_differences'])
        avg_median_diff = np.mean(measures['median_differences'])
        avg_range_diff = np.mean(measures['range_differences'])
        avg_skew_diff = np.mean(measures['skewness_differences'])
        avg_kurt_diff = np.mean(measures['kurtosis_differences'])

        print(f"Ort. Mean Farkı (norm): {avg_mean_diff:.4f}")
        print(f"Ort. Std Farkı (norm): {avg_std_diff:.4f}")
        print(f"Ort. Median Farkı (norm): {avg_median_diff:.4f}")
        print(f"Ort. Range Farkı: {avg_range_diff:.4f}")
        print(f"Ort. Skewness Farkı: {avg_skew_diff:.4f}")
        print(f"Ort. Kurtosis Farkı: {avg_kurt_diff:.4f}")

        stat_score = 100 - min(100, (avg_mean_diff + avg_std_diff + avg_median_diff) * 20)
        print(f"İstatistiksel Benzerlik Skoru: {stat_score:.2f}%")

        return {
            'measures': measures,
            'avg_mean_diff': avg_mean_diff,
            'avg_std_diff': avg_std_diff,
            'avg_median_diff': avg_median_diff,
            'avg_range_diff': avg_range_diff,
            'avg_skew_diff': avg_skew_diff,
            'avg_kurt_diff': avg_kurt_diff,
            'statistical_similarity_score': stat_score
        }

    def _feature_wise_comparison(self):
        """Feature-wise karşılaştırma"""
        n_features = self.original_data.shape[1]
        comparisons = []

        for i in range(n_features):
            orig_feat = self.original_data[:, i]
            synth_feat = self.synthetic_data[:, i]

            comparison = {
                'feature_name': self.feature_names[i],
                'orig_mean': np.mean(orig_feat),
                'synth_mean': np.mean(synth_feat),
                'orig_std': np.std(orig_feat),
                'synth_std': np.std(synth_feat),
                'orig_min': np.min(orig_feat),
                'synth_min': np.min(synth_feat),
                'orig_max': np.max(orig_feat),
                'synth_max': np.max(synth_feat)
            }
            comparisons.append(comparison)

        df = pd.DataFrame(comparisons)
        print(df.to_string(index=False))

        return {'comparisons': comparisons, 'dataframe': df}

    # =========================================================================
    # YENİ METRİKLER: MMD, INTRA-DIVERSITY, COVERAGE
    # =========================================================================

    def _mmd_analysis(self, gammas=None):
        """
        Maximum Mean Discrepancy - multi-kernel RBF ile.
        MMD = E[k(X,X)] + E[k(Y,Y)] - 2*E[k(X,Y)]
        0'a yakın = dağılımlar benzer.
        """
        if gammas is None:
            # Median heuristic'e dayalı birkaç farklı gamma
            pairwise_sq = euclidean_distances(self.original_data) ** 2
            nonzero_sq = pairwise_sq[pairwise_sq > 0]
            if len(nonzero_sq) == 0:
                # All points identical — use unit bandwidth
                median_sq = 1.0
            else:
                median_sq = np.median(nonzero_sq)
            gammas = [1.0 / (2 * median_sq * s) for s in [0.25, 0.5, 1.0, 2.0, 4.0]]

        mmd_scores = []
        for gamma in gammas:
            XX = rbf_kernel(self.original_data, self.original_data, gamma=gamma)
            YY = rbf_kernel(self.synthetic_data, self.synthetic_data, gamma=gamma)
            XY = rbf_kernel(self.original_data, self.synthetic_data, gamma=gamma)
            mmd = XX.mean() + YY.mean() - 2 * XY.mean()
            mmd_scores.append(max(0.0, mmd))  # sayısal negatiflik düzeltmesi

        mean_mmd = float(np.mean(mmd_scores))
        # 0'dan büyük küçük değer iyidir; normalize edilmiş skor (0=kötü, 100=iyi)
        mmd_quality = max(0.0, 100.0 * np.exp(-mean_mmd * 50))

        print(f"MMD (multi-kernel ort.): {mean_mmd:.6f}")
        print(f"Gamma değerleri: {len(gammas)} kernel")
        print(f"MMD Kalite Skoru: {mmd_quality:.2f}%  (100=mükemmel, 0=çok kötü)")
        if mean_mmd < 0.001:
            print("   ✅ Dağılımlar çok benzer (mode collapse riski yok)")
        elif mean_mmd < 0.01:
            print("   ⚠️ Hafif dağılım kayması")
        else:
            print("   ❌ Belirgin dağılım farkı — mode collapse veya distribution shift olabilir")

        return {
            'mmd_score': mean_mmd,
            'mmd_per_kernel': mmd_scores,
            'gammas': gammas,
            'mmd_quality_pct': mmd_quality
        }

    def _intra_diversity_analysis(self):
        """
        Intra-class çeşitlilik: sentetik ve gerçek örnekler içindeki
        ortalama çiftler-arası Öklid mesafesi.
        Sentetik < Gerçek → mode collapse belirtisi.
        """
        def mean_pairwise_dist(X):
            if len(X) < 2:
                return 0.0
            # Büyük setlerde örnekleme yap
            max_n = 500
            if len(X) > max_n:
                idx = np.random.choice(len(X), max_n, replace=False)
                X = X[idx]
            D = euclidean_distances(X)
            upper = D[np.triu_indices(len(X), k=1)]
            return float(upper.mean()) if len(upper) > 0 else 0.0

        real_div = mean_pairwise_dist(self.original_data)
        synth_div = mean_pairwise_dist(self.synthetic_data)

        ratio = synth_div / (real_div + 1e-10)
        # İdeal oran 1.0 — hem düşük (mode collapse) hem yüksek (out-of-distribution) cezalandır
        # ratio < 1: doğrusal düşüş | ratio > 1: üstel ceza (1.5'te ~60%, 2.0'da ~37%)
        if ratio <= 1.0:
            diversity_quality = ratio * 100.0
        else:
            diversity_quality = 100.0 * np.exp(-(ratio - 1.0))

        print(f"Gerçek veri intra-diversity:    {real_div:.4f}")
        print(f"Sentetik veri intra-diversity:  {synth_div:.4f}")
        print(f"Çeşitlilik Oranı (synth/real):  {ratio:.3f}")

        if 0.90 <= ratio <= 1.15:
            print("   ✅ Sentetik veri gerçek veriyle karşılaştırılabilir çeşitlilik gösteriyor")
        elif ratio < 0.90 and ratio >= 0.60:
            print("   ⚠️ Kısmi çeşitlilik kaybı — hafif mode collapse şüphesi")
        elif ratio < 0.60:
            print("   ❌ Düşük çeşitlilik — güçlü mode collapse belirtisi!")
        elif ratio > 1.15 and ratio <= 1.50:
            print("   ⚠️ Hafif over-diversity — bazı örnekler gerçek dağılım dışına çıkıyor olabilir")
        else:
            print("   ❌ Yüksek over-diversity — sentetik veri gerçek dağılımdan fazla sapıyor (out-of-distribution)")

        return {
            'real_diversity': real_div,
            'synthetic_diversity': synth_div,
            'diversity_ratio': ratio,
            'diversity_quality_pct': diversity_quality
        }

    def _coverage_analysis(self, k=5):
        """
        Coverage / Recall: gerçek minority veri noktalarının kaçı en az bir
        sentetik komşuya sahip? (k-NN epsilon-ball yaklaşımı)
        Precision: sentetik noktaların kaçı gerçek manifold içinde?
        Düşük recall → GAN gerçek veri manifoldunun sadece bir kısmını kapsıyor.
        Düşük precision → GAN gerçek dağılımın dışında örnekler üretiyor.
        """
        # Epsilon: gerçek veri içindeki ortalama k-NN mesafesi
        nn_real = NearestNeighbors(n_neighbors=min(k + 1, len(self.original_data)))
        nn_real.fit(self.original_data)
        real_dists, _ = nn_real.kneighbors(self.original_data)
        epsilon = float(np.mean(real_dists[:, 1:]))  # 1: kendisini çıkar

        # Recall: Her gerçek nokta için en yakın sentetik mesafeyi bul
        nn_synth = NearestNeighbors(n_neighbors=1)
        nn_synth.fit(self.synthetic_data)
        synth_dists, _ = nn_synth.kneighbors(self.original_data)
        nearest_synth_dist = synth_dists[:, 0]

        covered = (nearest_synth_dist <= epsilon)
        recall = float(covered.mean())
        coverage_rate = recall  # geriye dönük uyumluluk

        # Precision: Her sentetik nokta için en yakın gerçek noktaya mesafe ≤ epsilon
        nn_real2 = NearestNeighbors(n_neighbors=1)
        nn_real2.fit(self.original_data)
        synth_to_real_dists, _ = nn_real2.kneighbors(self.synthetic_data)
        nearest_real_dist = synth_to_real_dists[:, 0]

        valid_synth = (nearest_real_dist <= epsilon)
        precision = float(valid_synth.mean())

        print(f"Epsilon (gerçek k-NN ort.): {epsilon:.4f}")
        print(f"Recall  (kapsanan gerçek): {covered.sum()}/{len(self.original_data)} = {recall*100:.1f}%")
        print(f"Precision (geçerli sentetik): {valid_synth.sum()}/{len(self.synthetic_data)} = {precision*100:.1f}%")

        if recall >= 0.80:
            print("   ✅ Yüksek recall — sentetik veri gerçek manifoldu iyi kapsıyor")
        elif recall >= 0.50:
            print("   ⚠️ Orta recall — bazı bölgeler kapsanmamış")
        else:
            print("   ❌ Düşük recall — GAN sadece belirli modları üretiyor (mode collapse)")

        if precision >= 0.80:
            print("   ✅ Yüksek precision — sentetik örnekler gerçek manifold içinde")
        elif precision >= 0.50:
            print("   ⚠️ Orta precision — bazı sentetik örnekler gerçek dağılım dışında")
        else:
            print("   ❌ Düşük precision — sentetik verinin büyük kısmı gerçek dağılımla örtüşmüyor")

        return {
            'coverage_rate': coverage_rate,
            'recall': recall,
            'precision': precision,
            'covered_count': int(covered.sum()),
            'total_real': len(self.original_data),
            'valid_synth_count': int(valid_synth.sum()),
            'total_synth': len(self.synthetic_data),
            'epsilon': epsilon,
            'coverage_quality_pct': recall * 100
        }

    def _calculate_overall_quality(self, results):
        """
        Genel kalite skoru — 7 bileşenli ağırlıklı ortalama:
          KS benzerliği      %25
          Korelasyon         %20
          İstatistik         %20
          MMD kalitesi       %15
          Intra-diversity    %10
          Coverage           %10
        """
        ks_score   = results['ks_test']['avg_similarity']
        corr_score = results['correlation']['correlation_preservation_score']
        stat_score = results['statistics']['statistical_similarity_score']
        mmd_score  = results.get('mmd', {}).get('mmd_quality_pct', 0.0)
        div_score  = results.get('diversity', {}).get('diversity_quality_pct', 0.0)
        cov_score  = results.get('coverage', {}).get('coverage_quality_pct', 0.0)

        # Replace nan with 0 before weighting (robustness for edge cases)
        def _safe(v): return float(v) if (v is not None and not np.isnan(v)) else 0.0

        overall = (
            _safe(ks_score)   * 0.25 +
            _safe(corr_score) * 0.20 +
            _safe(stat_score) * 0.20 +
            _safe(mmd_score)  * 0.15 +
            _safe(div_score)  * 0.10 +
            _safe(cov_score)  * 0.10
        )
        return overall

    def plot_analysis(self, save_path=None):
        """Grafik çiz — tüm metrikler dahil latent space görselleştirme"""
        if not self.results:
            print("⚠️ Önce analiz yapılmalı!")
            return

        fig = plt.figure(figsize=(24, 20))
        gs = fig.add_gridspec(4, 3, hspace=0.40, wspace=0.35)

        # ── 1. KS Test ──────────────────────────────────────────────────────
        ax1 = fig.add_subplot(gs[0, :])
        ks_data = self.results['ks_test']
        colors = ['green' if p > 0.05 else 'red' for p in ks_data['p_values']]
        ax1.bar(range(len(self.feature_names)), ks_data['similarities'], color=colors, alpha=0.7)
        ax1.axhline(y=90, color='orange', linestyle='--', label='Mükemmel Eşik (90%)')
        ax1.set_xlabel('Features')
        ax1.set_ylabel('Benzerlik (%)')
        ax1.set_title('KS Test - Feature Benzerlik Skorları')
        ax1.set_xticks(range(len(self.feature_names)))
        ax1.set_xticklabels(self.feature_names, rotation=45, ha='right')
        ax1.legend()
        ax1.grid(alpha=0.3)

        # ── 2-4. Korelasyon matrisleri ───────────────────────────────────────
        ax2 = fig.add_subplot(gs[1, 0])
        corr_orig = self.results['correlation']['original_corr_matrix']
        im2 = ax2.imshow(corr_orig, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
        ax2.set_title('Orijinal Korelasyon')
        plt.colorbar(im2, ax=ax2)

        ax3 = fig.add_subplot(gs[1, 1])
        corr_synth = self.results['correlation']['synthetic_corr_matrix']
        im3 = ax3.imshow(corr_synth, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
        ax3.set_title('Sentetik Korelasyon')
        plt.colorbar(im3, ax=ax3)

        ax4 = fig.add_subplot(gs[1, 2])
        corr_diff = np.abs(corr_orig - corr_synth)
        im4 = ax4.imshow(corr_diff, cmap='Reds', aspect='auto', vmin=0, vmax=1)
        ax4.set_title('Korelasyon Farkı')
        plt.colorbar(im4, ax=ax4)

        # ── 5. İstatistiksel ölçümler ────────────────────────────────────────
        ax5 = fig.add_subplot(gs[2, 0])
        stat_measures = self.results['statistics']
        measure_names = ['Mean', 'Std', 'Median', 'Range', 'Skewness', 'Kurtosis']
        measure_values = [
            stat_measures['avg_mean_diff'],
            stat_measures['avg_std_diff'],
            stat_measures['avg_median_diff'],
            stat_measures['avg_range_diff'],
            stat_measures['avg_skew_diff'],
            stat_measures['avg_kurt_diff']
        ]
        ax5.barh(measure_names, measure_values, color='skyblue', alpha=0.7)
        ax5.set_xlabel('Ortalama Fark')
        ax5.set_title('İstatistiksel Ölçümler')
        ax5.grid(alpha=0.3, axis='x')

        # ── 6. Latent Space (t-SNE / UMAP) ──────────────────────────────────
        ax6 = fig.add_subplot(gs[2, 1])
        try:
            n_real   = len(self.original_data)
            n_synth  = len(self.synthetic_data)
            max_pts  = 300
            r_idx = np.random.choice(n_real,  min(n_real,  max_pts), replace=False)
            s_idx = np.random.choice(n_synth, min(n_synth, max_pts), replace=False)
            combined = np.vstack([self.original_data[r_idx], self.synthetic_data[s_idx]])
            labels_ls = np.array(['Gerçek'] * len(r_idx) + ['Sentetik'] * len(s_idx))

            if UMAP_AVAILABLE:
                reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15)
                method_name = 'UMAP'
            else:
                perp = min(30, len(combined) - 1)
                reducer = TSNE(n_components=2, random_state=42, perplexity=perp, max_iter=500)
                method_name = 't-SNE'

            emb = reducer.fit_transform(combined)
            for lbl, color, marker in [('Gerçek', '#2196F3', 'o'), ('Sentetik', '#FF5722', '^')]:
                mask = labels_ls == lbl
                ax6.scatter(emb[mask, 0], emb[mask, 1], c=color, label=lbl,
                            alpha=0.6, s=30, marker=marker)
            ax6.set_title(f'Latent Space ({method_name})\nGerçek vs Sentetik')
            ax6.legend(fontsize=8)
            ax6.grid(alpha=0.3)
        except Exception as e:
            ax6.text(0.5, 0.5, f'Latent space hatası:\n{e}',
                     ha='center', va='center', transform=ax6.transAxes, fontsize=8)
            ax6.set_title('Latent Space (Hata)')

        # ── 7. Diversity bar karşılaştırması ─────────────────────────────────
        ax7 = fig.add_subplot(gs[2, 2])
        div_res = self.results.get('diversity', {})
        if div_res:
            bars7 = ax7.bar(
                ['Gerçek\nDiversity', 'Sentetik\nDiversity'],
                [div_res.get('real_diversity', 0), div_res.get('synthetic_diversity', 0)],
                color=['#2196F3', '#FF5722'], alpha=0.7
            )
            for b in bars7:
                ax7.text(b.get_x() + b.get_width()/2., b.get_height(),
                         f'{b.get_height():.3f}', ha='center', va='bottom', fontsize=9)
            ratio = div_res.get('diversity_ratio', 0)
            ax7.set_title(f'Intra-Class Diversity\nOran: {ratio:.2f}  '
                          f'({"✅" if ratio >= 0.9 else "⚠️" if ratio >= 0.6 else "❌"})')
            ax7.set_ylabel('Ort. Pairwise Mesafe')
            ax7.grid(alpha=0.3, axis='y')

        # ── 8. Genel kalite bileşenleri (6 metrik) ───────────────────────────
        ax8 = fig.add_subplot(gs[3, :])
        quality_components = [
            ('KS Test',      self.results['ks_test']['avg_similarity'],                              0.25),
            ('Korelasyon',   self.results['correlation']['correlation_preservation_score'],          0.20),
            ('İstatistik',   self.results['statistics']['statistical_similarity_score'],             0.20),
            ('MMD',          self.results.get('mmd', {}).get('mmd_quality_pct', 0.0),               0.15),
            ('Diversity',    self.results.get('diversity', {}).get('diversity_quality_pct', 0.0),   0.10),
            ('Coverage',     self.results.get('coverage', {}).get('coverage_quality_pct', 0.0),     0.10),
        ]
        labels8 = [f"{name}\n({score:.1f}%)\n[{weight*100:.0f}%]"
                   for name, score, weight in quality_components]
        scores8 = [score for _, score, _ in quality_components]
        colors8 = ['green' if s >= 90 else 'orange' if s >= 75 else 'red' for s in scores8]

        bars8 = ax8.bar(labels8, scores8, color=colors8, alpha=0.7)
        ax8.axhline(y=90, color='green',  linestyle='--', alpha=0.5, label='Mükemmel (90%)')
        ax8.axhline(y=75, color='orange', linestyle='--', alpha=0.5, label='İyi (75%)')
        ax8.set_ylabel('Skor (%)')
        ax8.set_title(f'Kalite Bileşenleri — Genel Skor: {self.results["overall_quality"]:.2f}%  '
                      f'(MMD={self.results.get("mmd",{}).get("mmd_score",0):.5f}  |  '
                      f'Coverage={self.results.get("coverage",{}).get("coverage_rate",0)*100:.1f}%)')
        ax8.legend()
        ax8.grid(alpha=0.3, axis='y')
        ax8.set_ylim(0, 110)
        for b in bars8:
            h = b.get_height()
            ax8.text(b.get_x() + b.get_width()/2., h,
                     f'{h:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=9)

        plt.suptitle('Sentetik Veri Kalite Analizi — Kapsamlı Rapor (v3.0)',
                     fontsize=16, fontweight='bold', y=0.995)

        if save_path:
            os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ Grafik kaydedildi: {save_path}")

        plt.close()


# ============================================================================
# PER-EPOCH DIVERSITY TRACKER — GAN eğitimi sırasında kullanılır
# ============================================================================

class GANDiversityTracker:
    """
    GAN eğitimi sırasında epoch bazında çeşitlilik metrikleri kaydeder.
    Mode collapse'ı erken tespit etmek için tasarlanmıştır.

    Kullanım (GAN training loop'unun içinde):
    -----------------------------------------
        tracker = GANDiversityTracker()
        for epoch in range(n_epochs):
            # ... generator güncelleme ...
            fake_samples = generator.predict(noise)
            tracker.record(epoch, fake_samples)

        tracker.plot('diversity_tracker.png')
        tracker.report()
    """

    def __init__(self, check_every=10):
        """
        check_every : int
            Kaç epoch'ta bir kayıt yapılacak (hesaplama maliyetini azaltır)
        """
        self.check_every = check_every
        self.epochs      = []
        self.mean_pw_dist = []   # ortalama pairwise distance
        self.std_pw_dist  = []   # std pairwise distance
        self.unique_ratio = []   # unique satır oranı (çok benzer örnekler var mı?)
        self.mmd_to_ref   = []   # referans gerçek veriye MMD (opsiyonel)
        self._ref_data    = None

    def set_reference(self, real_minority_data):
        """Karşılaştırma için gerçek minority verisini kaydet."""
        self._ref_data = np.array(real_minority_data)

    def record(self, epoch, fake_samples):
        """
        epoch       : int   — mevcut epoch numarası
        fake_samples: array — (N, n_features) üretilen örnekler
        """
        if epoch % self.check_every != 0:
            return

        X = np.array(fake_samples)
        if len(X) < 2:
            return

        self.epochs.append(epoch)

        # Ortalama pairwise mesafe
        max_n = 200
        if len(X) > max_n:
            idx = np.random.choice(len(X), max_n, replace=False)
            Xs = X[idx]
        else:
            Xs = X
        D = euclidean_distances(Xs)
        upper = D[np.triu_indices(len(Xs), k=1)]
        self.mean_pw_dist.append(float(upper.mean()))
        self.std_pw_dist.append(float(upper.std()))

        # Unique ratio — tinylik eşiği 1e-6
        rounded = np.round(X, decimals=4)
        unique_rows = len(set(map(lambda r: r.tobytes(), rounded)))
        self.unique_ratio.append(unique_rows / len(X))

        # MMD (sadece referans varsa)
        if self._ref_data is not None:
            pairwise_sq = euclidean_distances(self._ref_data) ** 2
            median_sq = np.median(pairwise_sq[pairwise_sq > 0]) + 1e-10
            gamma = 1.0 / (2 * median_sq)
            XX = rbf_kernel(self._ref_data, self._ref_data, gamma=gamma)
            YY = rbf_kernel(X, X, gamma=gamma)
            XY = rbf_kernel(self._ref_data, X, gamma=gamma)
            mmd = max(0.0, float(XX.mean() + YY.mean() - 2 * XY.mean()))
            self.mmd_to_ref.append(mmd)

    def report(self):
        """Özet raporu yazdır."""
        if not self.epochs:
            print("⚠️ Kayıt yok — record() çağrıldı mı?")
            return

        print(f"\n{'='*70}")
        print("📈 GAN EĞİTİM ÇEŞİTLİLİK RAPORU")
        print(f"{'='*70}")

        first_div = self.mean_pw_dist[0]  if self.mean_pw_dist  else 0
        last_div  = self.mean_pw_dist[-1] if self.mean_pw_dist  else 0
        change_pct = (last_div - first_div) / (first_div + 1e-10) * 100

        print(f"Epoch aralığı      : {self.epochs[0]} → {self.epochs[-1]}")
        print(f"İlk pairwise dist  : {first_div:.4f}")
        print(f"Son pairwise dist  : {last_div:.4f}  ({change_pct:+.1f}%)")
        print(f"Son unique ratio   : {self.unique_ratio[-1]*100:.1f}%")

        if self.mmd_to_ref:
            print(f"Son MMD (gerçeğe)  : {self.mmd_to_ref[-1]:.6f}")

        # Mode collapse uyarısı
        if last_div < first_div * 0.5:
            print("\n❌ UYARI: Pairwise mesafe yarıdan fazla düştü — MODE COLLAPSE ŞÜPHESİ!")
        elif self.unique_ratio and self.unique_ratio[-1] < 0.5:
            print("\n⚠️ UYARI: Unique ratio %50'nin altında — örnekler tekrar ediyor!")
        else:
            print("\n✅ Çeşitlilik stabil görünüyor")

        print(f"{'='*70}\n")

    def plot(self, save_path=None):
        """Epoch bazında çeşitlilik grafiği çiz."""
        if not self.epochs:
            print("⚠️ Kayıt yok!")
            return

        n_panels = 3 if self.mmd_to_ref else 2
        fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 4))
        if n_panels == 1:
            axes = [axes]

        # Pairwise distance
        axes[0].plot(self.epochs, self.mean_pw_dist, 'b-o', markersize=3, label='Ort.')
        if self.std_pw_dist:
            mn = np.array(self.mean_pw_dist)
            sd = np.array(self.std_pw_dist)
            axes[0].fill_between(self.epochs, mn - sd, mn + sd, alpha=0.2, color='blue')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Ort. Pairwise Mesafe')
        axes[0].set_title('Intra-Diversity (epoch bazlı)')
        axes[0].grid(alpha=0.3)

        # Unique ratio
        axes[1].plot(self.epochs, [r * 100 for r in self.unique_ratio],
                     'g-o', markersize=3)
        axes[1].axhline(50, color='red', linestyle='--', alpha=0.5, label='%50 eşiği')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Unique Ratio (%)')
        axes[1].set_title('Unique Örnek Oranı (epoch bazlı)')
        axes[1].set_ylim(0, 105)
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        # MMD
        if self.mmd_to_ref:
            axes[2].plot(self.epochs, self.mmd_to_ref, 'r-o', markersize=3)
            axes[2].set_xlabel('Epoch')
            axes[2].set_ylabel('MMD')
            axes[2].set_title('MMD (Gerçek Veriye Uzaklık)')
            axes[2].grid(alpha=0.3)

        plt.suptitle('GAN Eğitim Çeşitlilik Takibi', fontsize=13, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ Diversity tracker grafiği kaydedildi: {save_path}")
        plt.close()


# ============================================================================
# TÜM BALANCER'LARI TEST ET (GAN'lar dahil!)
# ============================================================================
def split_original_vs_synth_by_hash(X_before, X_after, decimals=8):
    # satırları yuvarlayıp bytes’a çevirerek hashlemek
    Xb = np.round(X_before, decimals=decimals)
    Xa = np.round(X_after,  decimals=decimals)

    before_set = set(map(lambda r: r.tobytes(), Xb))
    is_synth = np.array([row.tobytes() not in before_set for row in Xa], dtype=bool)

    X_synth = X_after[is_synth]
    X_orig_part = X_after[~is_synth]
    return X_orig_part, X_synth, is_synth

def test_all_balancers_comprehensive(dataset_id=2, balancer_ids=None, save_dir='./'):
    """
    Tüm balancer'ları test et - GAN'lar dahil!
    """
    try:
        from opt import (MLPipelineConfig, MLPipelineRunner,
                         DataLoaderFactory, DataBalancerFactory)
    except ImportError:
        print("❌ opt.py bulunamadı!")
        return None

    if balancer_ids is None:
        balancer_ids = [0, 1, 2, 3, 5, 6, 7, 8, 9]  # TÜM BALANCER'LAR (GAN'lar dahil)

    print(f"\n{'='*80}")
    print(f"🔬 TÜM BALANCER'LAR - KAPSAMLI ANALİZ")
    print(f"{'='*80}")
    print(f"Dataset: {DataLoaderFactory.get_available_datasets().get(dataset_id, 'Unknown')}")
    print(f"Balancer Sayısı: {len(balancer_ids)}")
    print(f"Test Edilecekler: {balancer_ids}")
    print(f"{'='*80}\n")

    all_results = []
    start_time_total = time.time()

    for idx, balancer_id in enumerate(balancer_ids, 1):
        balancer_name = DataBalancerFactory.get_available_balancers().get(
            balancer_id, f'Balancer_{balancer_id}'
        )

        print(f"\n{'#'*80}")
        print(f"[{idx}/{len(balancer_ids)}] Testing: {balancer_name} (ID={balancer_id})")
        print(f"{'#'*80}")

        try:
            # Config
            config = MLPipelineConfig()
            config.DATASET_ID = dataset_id
            config.BALANCING_METHOD = balancer_id
            config.MODELS_TO_COMPARE = ['lr']
            config.VERBOSE = False
            config.SHOW_PLOTS = False
            config.TLBO_ITERATIONS = 20

            # GAN özel ayarları — default epoch'u koru
            if balancer_id in [5, 6]:  # LSTM-GAN, GRU-GAN
                print(f"   ⚡ GAN Modu: {config.GAN_EPOCHS} epoch (default)")

            # Run — optimizasyon süresi zamana dahil değil
            runner = MLPipelineRunner(config)
            runner.step_1_load_data()
            runner.step_2_feature_selection()  # TLBO optimizasyonu burada (süreye dahil DEĞİL)

            X_before = runner.X_selected.copy()
            y_before = runner.y_selected if hasattr(runner, 'y_selected') else runner.y_original.copy()

            start_time = time.time()  # sadece balancing süresi ölçülüyor
            runner.step_3_data_balancing()
            X_after = runner.X_balanced
            y_after = runner.y_balanced

            if len(X_after) <= len(X_before):
                print(f"   ⚠️ Oversampling yapılmadı, atlıyorum...")
                continue

            # Minority class ve sentetik örnekler
            minority_class = np.argmin(np.bincount(y_before.astype(int)))
            original_minority = X_before[y_before == minority_class]
            X_orig_part, synthetic_samples, is_synth = split_original_vs_synth_by_hash(X_before, X_after, decimals=8)

            if len(synthetic_samples) == 0:
                print("   ⚠️ Sentetik örnek bulunamadı, atlıyorum...")
                continue

            # Sadece minority class sentetik örneklerini al (majority karışmasın)
            y_synthetic = y_after[is_synth]
            minority_synth_mask = (y_synthetic == minority_class)
            if minority_synth_mask.sum() > 0:
                synthetic_samples = synthetic_samples[minority_synth_mask]
            else:
                print("   ⚠️ Minority class sentetik örnek bulunamadı, tüm sentetik örnekler kullanılıyor...")

            # Feature names
            if hasattr(runner, 'selected_feature_names'):
                feature_names = runner.selected_feature_names
            else:
                feature_names = [f'Feature_{i}' for i in range(X_after.shape[1])]

            # Analiz
            analyzer = ComprehensiveSyntheticDataAnalyzer()
            results = analyzer.analyze(
                original_data=original_minority,
                synthetic_data=synthetic_samples,
                feature_names=feature_names
            )

            execution_time = time.time() - start_time

            # 5-fold CV — fold bazlı F1 skorları (post-hoc power için)
            try:
                from sklearn.linear_model import LogisticRegression
                from sklearn.model_selection import StratifiedKFold, cross_val_score
                from sklearn.preprocessing import StandardScaler as _SS
                _scaler = _SS()
                _X_cv = _scaler.fit_transform(X_after)
                _clf = LogisticRegression(max_iter=300, random_state=42, n_jobs=1)
                _cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                _f1_folds = cross_val_score(_clf, _X_cv, y_after,
                                            cv=_cv, scoring='f1_weighted', n_jobs=1)
                f1_fold_scores = _f1_folds.tolist()
                f1_mean = float(np.mean(_f1_folds))
            except Exception:
                f1_fold_scores = []
                f1_mean = float('nan')

            # Sonuçları kaydet (grafik öncesinde — kayıp önlemi)
            summary = {
                'balancer_id': balancer_id,
                'balancer_name': balancer_name,
                'overall_quality': results['overall_quality'],
                'ks_similarity': results['ks_test']['avg_similarity'],
                'correlation_preservation': results['correlation']['correlation_preservation_score'],
                'statistical_similarity': results['statistics']['statistical_similarity_score'],
                'mmd_score': results.get('mmd', {}).get('mmd_score', None),
                'mmd_quality_pct': results.get('mmd', {}).get('mmd_quality_pct', None),
                'intra_diversity_ratio': results.get('diversity', {}).get('diversity_ratio', None),
                'coverage_rate': results.get('coverage', {}).get('coverage_rate', None),
                'recall': results.get('coverage', {}).get('recall', None),
                'precision': results.get('coverage', {}).get('precision', None),
                'n_similar_features': results['ks_test']['n_similar'],
                'n_total_features': results['ks_test']['n_total'],
                'execution_time': execution_time,
                'optuna_search_time': getattr(runner, 'execution_times', {}).get('optuna_search', float('nan')),
                'final_training_time': getattr(runner, 'execution_times', {}).get('final_training', float('nan')),
                'f1_cv_mean': f1_mean,
                'f1_fold_scores': str(f1_fold_scores),  # CSV için string
            }
            all_results.append(summary)

            _optuna_t = getattr(runner, 'execution_times', {}).get('optuna_search', None)
            _train_t = getattr(runner, 'execution_times', {}).get('final_training', None)
            if _optuna_t is not None and _train_t is not None:
                print(f"\n[OK] {balancer_name} tamamlandi! (Toplam: {execution_time:.1f}s | Optuna: {_optuna_t:.1f}s | Egitim: {_train_t:.1f}s)")
            else:
                print(f"\n[OK] {balancer_name} tamamlandi! (Sure: {execution_time:.1f}s)")
            print(f"   Genel Kalite: {results['overall_quality']:.2f}%")

            # Grafik kaydet (hata olsa bile sonuçlar korunur)
            safe_name = balancer_name.replace(" ", "_").replace("+", "plus")
            try:
                analyzer.plot_analysis(save_path=f'{save_dir}/analysis_{safe_name}.png')
            except Exception as plot_err:
                print(f"   ⚠️ Grafik kaydedilemedi: {plot_err}")

        except Exception as e:
            print(f"\n❌ {balancer_name} başarısız: {e}")
            import traceback
            traceback.print_exc()
            continue

    total_time = time.time() - start_time_total

    # Karşılaştırma tablosu
    if all_results:
        df = pd.DataFrame(all_results)
        df = df.sort_values('overall_quality', ascending=False)

        print(f"\n{'='*80}")
        print(f"🏆 BALANCER KARŞILAŞTIRMA - KAPSAMLI ANALİZ")
        print(f"{'='*80}")
        print(df.to_string(index=False))
        print(f"{'='*80}")

        # En iyi 3
        print(f"\n🥇🥈🥉 TOP 3 BALANCER:")
        for rank, (_, row) in enumerate(df.head(3).iterrows()):
            medal = ["🥇", "🥈", "🥉"][rank]
            mmd_str = f"MMD={row['mmd_score']:.5f}" if row.get('mmd_score') is not None else "MMD=N/A"
            cov_str = f"Cov={row['coverage_rate']*100:.1f}%" if row.get('coverage_rate') is not None else "Cov=N/A"
            div_str = f"Div={row['intra_diversity_ratio']:.2f}" if row.get('intra_diversity_ratio') is not None else "Div=N/A"
            print(f"{medal} {row['balancer_name']}: {row['overall_quality']:.2f}% "
                  f"(KS={row['ks_similarity']:.1f}%, Corr={row['correlation_preservation']:.1f}%, "
                  f"Stat={row['statistical_similarity']:.1f}%, {mmd_str}, {cov_str}, {div_str})")

        # Toplam süre
        print(f"\n⏱️ Toplam Süre: {total_time/60:.1f} dakika")
        print(f"   Ortalama: {total_time/len(all_results):.1f}s/balancer")

        # Kaydet
        os.makedirs(save_dir, exist_ok=True)
        csv_path = f'{save_dir}/comprehensive_balancer_comparison.csv'
        df.to_csv(csv_path, index=False)
        print(f"\n✅ Sonuçlar kaydedildi: {csv_path}")

        return df
    else:
        print("\n❌ Hiç başarılı sonuç yok!")
        return None


# ============================================================================
# MENÜ SİSTEMİ
# ============================================================================

# ============================================================================
# POST-HOC PAİRWİSE ANALİZ — HOLM-BONFERRONİ DÜZELTMESİ
# ============================================================================

def posthoc_holm_bonferroni_analysis(df, metrics=None, save_dir='./gan_results', alpha=0.05):
    """
    Tüm balancer çiftleri için eksiksiz post-hoc istatistiksel analiz.

    Adımlar:
      1. Friedman omnibus testi (parametrik olmayan k-örnek karşılaştırma).
         Anlamlıysa post-hoc'a geç; değilse gruba ait fark tespit edilemez.
      2. C(k,2) ikili Wilcoxon signed-rank testi (dataset ekseni üzerinde).
      3. Holm-Bonferroni düzeltmesi — tüm testlerin p-değerlerini birlikte düzelt.
         (Bonferroni'ye kıyasla daha güçlü, FDR'den daha muhafazakâr.)
      4. Tam matris CSV + heatmap (-log10 ölçeğinde) + Friedman sıralama grafiği.

    Args:
        df       : ALL_DATASETS_COMPARISON.csv DataFrame'i
        metrics  : karşılaştırılacak sütun listesi (None → varsayılan 5 metrik)
        save_dir : çıktı dizini
        alpha    : aile bazlı hata oranı (FWER)

    Returns:
        pd.DataFrame — tüm metriklere ait düzeltilmiş sonuçlar
    """
    from scipy.stats import friedmanchisquare, wilcoxon, norm
    from itertools import combinations

    os.makedirs(save_dir, exist_ok=True)

    if metrics is None:
        metrics = ['overall_quality', 'ks_similarity', 'coverage_rate',
                   'mmd_score', 'intra_diversity_ratio']

    balancers = sorted(df['balancer_name'].unique())
    datasets  = sorted(df['dataset_id'].unique())
    n_b       = len(balancers)

    # fold bazli F1 varsa metriklere ekle (power: n = 5 fold x n_ds)
    has_folds = ('f1_fold_scores' in df.columns and
                 df['f1_fold_scores'].notna().any() and
                 df['f1_fold_scores'].astype(str).str.strip().ne('[]').any())
    if has_folds and 'f1_weighted_cv' not in (metrics or []):
        metrics = list(metrics) + ['f1_weighted_cv']

    SEP1 = "=" * 80
    SEP2 = "-" * 70
    print(f"\n{SEP1}")
    print(f"POST-HOC PAIRWISE ANALIZ -- HOLM-BONFERRONI DUZELTMESI")
    print(f"{SEP1}")
    print(f"Balancer  : {n_b}  |  Dataset : {len(datasets)}")
    print(f"Ikili cift: C({n_b},2) = {n_b*(n_b-1)//2}  |  alpha (FWER) = {alpha}")
    print(f"Metrikler : {metrics}")
    if has_folds:
        n_obs = 5 * len(datasets)
        print(f"  -> f1_weighted_cv: 5-fold CV skorlari kullaniliyor "
              f"(n = 5 x {len(datasets)} = {n_obs}; min p ~ {1/(2**n_obs):.2e})")

    all_rows = []

    for metric in metrics:
        print(f"\n{SEP2}")
        print(f"  METRIK: {metric.upper()}")
        print(f"{SEP2}")

        # ── f1_weighted_cv için fold bazlı matris ─────────────────────────
        if metric == 'f1_weighted_cv' and has_folds:
            import ast
            # Her balancer için tüm fold skorlarını (tüm datasetler dahil) topla
            fold_scores = {}
            for bal in balancers:
                sub = df[df['balancer_name'] == bal]['f1_fold_scores']
                all_folds = []
                for cell in sub:
                    try:
                        vals = ast.literal_eval(str(cell))
                        if isinstance(vals, list) and len(vals) > 0:
                            all_folds.extend(vals)
                    except Exception:
                        pass
                if all_folds:
                    fold_scores[bal] = all_folds

            # Tüm balancerlar için eşit uzunluğa kes
            bal_v   = [b for b in balancers if b in fold_scores]
            min_len = min(len(fold_scores[b]) for b in bal_v) if bal_v else 0
            if min_len < 5 or len(bal_v) < 3:
                print(f"  [ATLANDI] Yetersiz fold verisi.")
                continue
            mat_v   = np.array([fold_scores[b][:min_len] for b in bal_v])
            n_valid = len(bal_v)
            n_ds    = min_len
            flip    = False
            print(f"  Gozlem birimi: fold skoru  (n = {n_ds} per balancer)")
        else:
            # Standart: dataset bazlı tek metrik
            scores = {}
            for bal in balancers:
                sub = df[df['balancer_name'] == bal][['dataset_id', metric]].dropna()
                scores[bal] = dict(zip(sub['dataset_id'], sub[metric]))

            common_ds = set(datasets)
            for bal in balancers:
                common_ds &= set(scores[bal].keys())
            common_ds = sorted(common_ds)
            n_ds = len(common_ds)

            flip = (metric == 'mmd_score')

            mat = np.array([
                [(-1 if flip else 1) * scores[bal].get(ds, np.nan) for ds in common_ds]
                for bal in balancers
            ])

            valid_mask = ~np.any(np.isnan(mat), axis=1)
            mat_v     = mat[valid_mask]
            bal_v     = [b for b, ok in zip(balancers, valid_mask) if ok]
            n_valid   = len(bal_v)
            print(f"  Gozlem birimi: dataset  (n = {n_ds})")

        if n_ds < 3 or n_valid < 3:
            print(f"  [ATLANDI] Yetersiz veri (dataset={n_ds}, balancer={n_valid})")
            continue

        # 1. Friedman omnibus testi
        friedman_stat, friedman_p = friedmanchisquare(*[mat_v[i] for i in range(n_valid)])
        omnibus_sig = "***" if friedman_p < 0.001 else "**" if friedman_p < 0.01 \
                      else "*"  if friedman_p < 0.05 else "ns"
        print(f"\n  Friedman Omnibus: chi2={friedman_stat:.4f}, "
              f"p={friedman_p:.6f} {omnibus_sig}  (n={n_ds} dataset)")

        if friedman_p >= alpha:
            print(f"  -> Omnibus anlamli degil; post-hoc atlaniyor.")

        # effect size helper (rank-biserial r; Cohen benchmarks: <.10 neg, .10-.30 small, .30-.50 med, >.50 large)
        def _r_label(r_val):
            r_val = abs(r_val)
            if r_val < 0.10: return 'neg'
            if r_val < 0.30: return 'small'
            if r_val < 0.50: return 'med'
            return 'large'

        # 2. Tüm ikili Wilcoxon testleri + effect size r = |Z|/sqrt(n)
        pairs = list(combinations(range(n_valid), 2))
        raw   = []
        for i, j in pairs:
            x, y = mat_v[i], mat_v[j]
            diff = x - y
            if np.all(diff == 0):
                raw.append({'i': i, 'j': j, 'stat': 0.0, 'p_raw': 1.0, 'effect_r': 0.0})
                continue
            try:
                stat, p_raw = wilcoxon(x, y, alternative='two-sided',
                                       zero_method='wilcox')
            except Exception:
                p_raw, stat = 1.0, 0.0
            z_approx = norm.ppf(1 - p_raw / 2) if p_raw < 1.0 else 0.0
            effect_r  = abs(z_approx) / np.sqrt(n_ds)
            raw.append({'i': i, 'j': j, 'stat': stat, 'p_raw': p_raw, 'effect_r': effect_r})

        # 3. Holm-Bonferroni duzeltmesi
        m = len(raw)
        raw.sort(key=lambda r: r['p_raw'])
        for rank, r in enumerate(raw):
            r['p_holm'] = min(1.0, r['p_raw'] * (m - rank))
        # monotonluk garantisi (Holm stepdown)
        for k in range(1, m):
            raw[k]['p_holm'] = max(raw[k]['p_holm'], raw[k-1]['p_holm'])

        # 4. Matrisleri doldur (p_holm + effect_r)
        adj_p_mat  = np.ones((n_valid, n_valid))
        effect_mat = np.zeros((n_valid, n_valid))
        for r in raw:
            adj_p_mat[r['i'],  r['j']]  = r['p_holm']
            adj_p_mat[r['j'],  r['i']]  = r['p_holm']
            effect_mat[r['i'], r['j']]  = r['effect_r']
            effect_mat[r['j'], r['i']]  = r['effect_r']
        np.fill_diagonal(adj_p_mat,  np.nan)
        np.fill_diagonal(effect_mat, np.nan)

        # Ortalama siralama (Friedman — yüksek=iyi)
        from scipy.stats import rankdata
        rank_mat   = np.apply_along_axis(rankdata, 0, mat_v)
        mean_ranks = rank_mat.mean(axis=1)

        n_sig = sum(1 for r in raw if r['p_holm'] < alpha)
        print(f"  Holm duzeltmesi -> {n_sig}/{m} cift anlamli (alpha={alpha})")

        # 5. Konsol tablosu (p_raw | p_holm | Sig | r | Effect | Diff)
        hdr = (f"  {'Balancer A':22s} {'Balancer B':22s}"
               f" {'p_raw':>9s} {'p_holm':>9s} {'Sig':>4s}"
               f" {'r':>6s} {'Effect':>7s} {'Diff':>8s}")
        print(f"\n{hdr}")
        print(f"  {'-'*90}")
        for r in sorted(raw, key=lambda x: x['p_holm']):
            ba, bb = bal_v[r['i']], bal_v[r['j']]
            sig_lbl = "***" if r['p_holm'] < 0.001 else "**" if r['p_holm'] < 0.01 \
                      else "*" if r['p_holm'] < 0.05 else "ns"
            diff_val = float(np.mean(mat_v[r['i']]) - np.mean(mat_v[r['j']]))
            r_lbl = _r_label(r['effect_r'])
            print(f"  {ba:22s} {bb:22s} {r['p_raw']:9.4f} {r['p_holm']:9.4f}"
                  f" {sig_lbl:>4s} {r['effect_r']:6.3f} {r_lbl:>7s} {diff_val:+8.3f}")
        # Adjusted threshold footnote
        print(f"\n  [Note] Holm-Bonferroni: threshold for rank k = alpha/(m-k+1), m={m}, alpha={alpha}")
        print(f"         Effect r: |Z|/sqrt(n), n={n_ds}{'  [5 folds x datasets]' if metric=='f1_weighted_cv' else ' datasets'}")
        print(f"         r benchmarks: <0.10 negligible | 0.10-0.30 small | 0.30-0.50 medium | >0.50 large")

        # 6. Heatmap (p_holm) + Effect size heatmap + Friedman ranking
        fig, (ax1, ax_eff, ax2) = plt.subplots(1, 3, figsize=(22, max(6, n_valid * 0.7)))

        # Panel 1 — Holm-Bonferroni corrected p (−log10 scale)
        log_p = -np.log10(np.where(np.isnan(adj_p_mat), np.nan,
                                   np.clip(adj_p_mat, 1e-10, 1.0)))
        im = ax1.imshow(log_p, cmap='RdYlGn',
                        vmin=0, vmax=max(3, np.nanmax(log_p)),
                        aspect='auto')
        ax1.set_xticks(range(n_valid))
        ax1.set_yticks(range(n_valid))
        lbls = [b[:14] for b in bal_v]
        ax1.set_xticklabels(lbls, rotation=45, ha='right', fontsize=8)
        ax1.set_yticklabels(lbls, fontsize=8)
        plt.colorbar(im, ax=ax1, label='-log10(p_holm)')
        for ii in range(n_valid):
            for jj in range(n_valid):
                if ii != jj and not np.isnan(adj_p_mat[ii, jj]):
                    p  = adj_p_mat[ii, jj]
                    er = effect_mat[ii, jj]
                    sig_txt = "***" if p < 0.001 else "**" if p < 0.01 \
                              else "*" if p < 0.05 else "ns"
                    cell_txt = f"{sig_txt}\nr={er:.2f}"
                    ax1.text(jj, ii, cell_txt, ha='center', va='center',
                             fontsize=5, fontweight='bold',
                             color='white' if log_p[ii, jj] > 2 else 'black')
        ax1.set_title(f'Holm-Bonferroni p (−log10)\n{metric}  '
                      f'({n_sig}/{m} sig., alpha={alpha})', fontweight='bold')

        # Panel 2 — Effect size r heatmap
        im2 = ax_eff.imshow(effect_mat, cmap='Blues', vmin=0, vmax=1.0, aspect='auto')
        ax_eff.set_xticks(range(n_valid))
        ax_eff.set_yticks(range(n_valid))
        ax_eff.set_xticklabels(lbls, rotation=45, ha='right', fontsize=8)
        ax_eff.set_yticklabels(lbls, fontsize=8)
        plt.colorbar(im2, ax=ax_eff, label='Effect size r')
        for ii in range(n_valid):
            for jj in range(n_valid):
                if ii != jj and not np.isnan(effect_mat[ii, jj]):
                    er  = effect_mat[ii, jj]
                    lbl = _r_label(er)
                    ax_eff.text(jj, ii, f"{er:.2f}\n{lbl}", ha='center', va='center',
                                fontsize=5, color='white' if er > 0.6 else 'black')
        ax_eff.set_title(f'Effect Size r = |Z|/sqrt(n)\nn={n_ds}', fontweight='bold')

        # Panel 3 — Friedman mean rank bar chart
        order   = np.argsort(mean_ranks)[::-1]
        colors_ = ['#2ecc71' if k == order[0] else '#3498db' for k in order]
        bars    = ax2.barh(range(n_valid),
                           [mean_ranks[k] for k in order],
                           color=colors_, alpha=0.85)
        ax2.set_yticks(range(n_valid))
        ax2.set_yticklabels([bal_v[k][:18] for k in order], fontsize=8)
        ax2.set_xlabel('Mean Friedman Rank (higher = better)')
        ax2.set_title(f'Friedman Ranking\nchi2={friedman_stat:.2f}, '
                      f'p={friedman_p:.4f} {omnibus_sig}', fontweight='bold')
        ax2.axvline(mean_ranks.mean(), color='red', ls='--', alpha=0.5, label='Mean')
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.3, axis='x')
        for bar, k in zip(bars, order):
            ax2.text(mean_ranks[k] + 0.05,
                     bar.get_y() + bar.get_height() / 2,
                     f'{mean_ranks[k]:.2f}', va='center', fontsize=8)

        n_desc = (f"n = 5 folds x {len(datasets)} datasets = {5*len(datasets)} observations"
                  if metric == 'f1_weighted_cv'
                  else f"n = {n_ds} datasets")
        footnote = (
            f"Statistical note: Pairwise Wilcoxon signed-rank tests; Holm-Bonferroni stepdown "
            f"correction (FWER alpha={alpha}, m={m} comparisons; adjusted threshold at rank k: "
            f"alpha/(m-k+1)). Effect size r = |Z|/sqrt(n), {n_desc}. "
            f"Cohen benchmarks: r<0.10 negligible, 0.10-0.30 small, 0.30-0.50 medium, >0.50 large."
        )
        plt.suptitle(
            f'Post-Hoc Pairwise Analysis -- {metric}\n'
            f'Wilcoxon + Holm-Bonferroni  |  {n_ds} datasets  |  '
            f'{n_sig}/{m} significant pairs',
            fontsize=11, fontweight='bold')
        plt.tight_layout(rect=[0, 0.06, 1, 1])
        fig.text(0.5, 0.01, footnote, ha='center', fontsize=7,
                 style='italic', wrap=True,
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.6))
        safe_m = metric.replace('/', '_')
        fig_path = f'{save_dir}/posthoc_{safe_m}.png'
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  -> Grafik: {fig_path}")

        # Satır listesi (CSV için) — effect_r already in r dict from Wilcoxon loop
        for r in raw:
            ba, bb = bal_v[r['i']], bal_v[r['j']]
            diff_val = float(np.mean(mat_v[r['i']]) - np.mean(mat_v[r['j']]))
            all_rows.append({
                'metric':             metric,
                'balancer_a':         ba,
                'balancer_b':         bb,
                'mean_a':             float(np.mean(mat_v[r['i']])),
                'mean_b':             float(np.mean(mat_v[r['j']])),
                'mean_diff':          diff_val,
                'wilcoxon_stat':      r['stat'],
                'p_raw':              r['p_raw'],
                'p_holm':             r['p_holm'],
                'sig_label':          ("***" if r['p_holm'] < 0.001 else "**" if r['p_holm'] < 0.01
                                       else "*" if r['p_holm'] < 0.05 else "ns"),
                'significant':        r['p_holm'] < alpha,
                'effect_r':           r['effect_r'],
                'effect_size_label':  _r_label(r['effect_r']),
                'friedman_stat':      friedman_stat,
                'friedman_p':         friedman_p,
                'n_obs':              n_ds,
                'correction':         f'Holm-Bonferroni (m={m}, alpha={alpha})',
            })

    if not all_rows:
        print("\n⚠️ Hiç sonuç üretilemedi.")
        return None

    out_df = pd.DataFrame(all_rows)
    csv_path = f'{save_dir}/posthoc_holm_bonferroni_complete.csv'
    out_df.to_csv(csv_path, index=False)

    SEP1 = "=" * 80
    print(f"\n{SEP1}")
    print(f"TAM POST-HOC RAPORU -- HOLM-BONFERRONI DUZELTMESI")
    print(f"{SEP1}")
    print(f"  CSV  : {csv_path}")
    print(f"  Toplam karsilastirma : {len(out_df)}")
    raw_sig  = (out_df['p_raw']  < alpha).sum()
    holm_sig = out_df['significant'].sum()
    print(f"  Anlamli (Holm alpha={alpha})  : {holm_sig}/{len(out_df)}")
    print(f"  Duzeltmesiz anlamli           : {raw_sig}/{len(out_df)}"
          f"  (inflate: +{raw_sig - holm_sig} test)")
    print(f"\n  Effect size distribution (r):")
    for lbl, lo, hi in [('large (>0.50)', 0.50, 1.01),
                         ('medium (0.30-0.50)', 0.30, 0.50),
                         ('small (0.10-0.30)', 0.10, 0.30),
                         ('negligible (<0.10)', 0.00, 0.10)]:
        cnt = ((out_df['effect_r'] >= lo) & (out_df['effect_r'] < hi)).sum()
        print(f"    {lbl:22s}: {cnt}")
    print(f"\n  Methodology note (for table captions):")
    print(f"    Pairwise Wilcoxon signed-rank tests across datasets.")
    print(f"    Multiple comparison correction: Holm-Bonferroni stepdown (FWER = {alpha}).")
    print(f"    Adjusted threshold at sorted rank k: alpha/(m-k+1).")
    print(f"    Effect size: r = |Z|/sqrt(n)  [Cohen 1988: <.10 neg, .10-.30 sm, .30-.50 med, >.50 lg].")
    if has_folds:
        n_obs_f = 5 * len(datasets)
        print(f"    f1_weighted_cv uses fold-level observations: n = 5 folds x {len(datasets)} datasets = {n_obs_f}.")
    print(f"{SEP1}")
    return out_df


if __name__ == "__main__":
    print("""
╔════════════════════════════════════════════════════════════════╗
║      KAPSAMLI BALANCER ANALİZ SİSTEMİ v2.0                    ║
║                GAN'lar DAHİL! ⚡                               ║
╚════════════════════════════════════════════════════════════════╝

Seçenekler:
1. TÜM BALANCER'LAR (GAN'lar dahil) - ~30-60 dk ⚡
2. GAN'lar HARİÇ - ~10-15 dk
3. Sadece SMOTE Varyantları - ~5 dk ⚡
4. Custom - Manuel seçim
5. Çıkış
    """)

    choice = input("Seçiminiz (1-5): ").strip()

    if choice == "1":
        print("\n🚀 TÜM BALANCER'LAR (GAN'lar dahil)")
        confirm = input("⚠️ Bu 30-60 dk sürebilir. Devam? (y/n): ").lower()
        if confirm.startswith('y'):
            df = test_all_balancers_comprehensive(
                dataset_id=7,
                balancer_ids=[0, 1, 2, 3, 5, 6, 7, 8, 9]
            )

    elif choice == "2":
        print("\n⚡ GAN'lar HARİÇ")
        df = test_all_balancers_comprehensive(
            dataset_id=1,
            balancer_ids=[0, 1, 2, 3, 7, 8, 9]
        )

    elif choice == "3":
        print("\n⚡ SADECE SMOTE VARYANTLARI")
        df = test_all_balancers_comprehensive(
            dataset_id=1,
            balancer_ids=[1, 7, 9]  # SMOTE, Borderline, SMOTE+Tomek
        )

    elif choice == "4":
        print("\n📝 CUSTOM TEST")
        print("\nBalancer'lar:")
        print("0: ADASYN | 1: SMOTE | 2: Quadratic | 3: Cubic")
        print("5: LSTM-GAN ⚡ | 6: GRU-GAN ⚡")
        print("7: Borderline SMOTE | 8: Tomek | 9: SMOTE+Tomek")

        ids = input("\nID'ler (virgülle, ör: 1,5,6,7): ").strip()
        balancer_ids = [int(x.strip()) for x in ids.split(',')]

        dataset = input("Dataset (1=WDBC, 2=Diabetes): ").strip()
        dataset_id = int(dataset) if dataset else 1

        df = test_all_balancers_comprehensive(
            dataset_id=dataset_id,
            balancer_ids=balancer_ids
        )

    elif choice == "5":
        print("\n👋 Güle güle!")

    else:
        print("\n❌ Geçersiz seçim!")

    print("\n✅ Program sonlandı.")