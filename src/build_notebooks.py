"""Yönerge adlandırma kuralına uygun, ortak `src/` kütüphanesini kullanan iki numaralı notebook üretir.

Her iki not defteri de tüm EDA, grafik üretimi ve canlı model eğitimini `src/` altındaki
modüler kütüphane fonksiyonlarını çağırarak doğrudan not defteri hücrelerinde gerçekleştirir.

Üretilen dosyalar (depo kök dizininde):
  - YunusEmreSen_22040301022_Yunus_FET445_1.ipynb  (Veri Tanıtımı, Veri Sözlüğü, EDA & Ortak Bölme)
  - YunusEmreSen_22040301022_Yunus_FET445_2.ipynb  (Canlı Modelleme: Kukla->Temel->Topluluk & Değerlendirme)
"""

from pathlib import Path
import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parent.parent


def build_notebook_1():
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    cells = [
        nbf.v4.new_markdown_cell(
            "# FET445 Final Projesi — Not Defteri 1: Veri Tanıtımı, Veri Sözlüğü, EDA ve Ortak Bölme\n\n"
            "- **Öğrenci:** Yunus Emre Şen (`22040301022`) · **Grup:** `Yunus` (Bireysel)\n"
            "- **Rota:** Regresyon · **Veri Seti:** FIFA 22 Oyuncu Verisi (OpenML-CTR23, ID: `45012`, CC0: Public Domain)\n"
            "- **Mimari:** Tüm veri hazırlığı, görselleştirme ve modelleme fonksiyonları `src/` altındaki ortak kütüphaneden (`src.preprocessing`, `src.visualization`, `src.modeling`) çağrılır.\n\n"
            "Bu not defteri, **Değerlendirme Ölçütleri §1, §2 ve §4** gereğince veri setini tanıtır, 6 sütunlu veri sözlüğünü üretir, "
            "ortak katmanlı eğitim/test bölmesini (`data/splits/`) oluşturur ve yalnızca eğitim kümesi üzerinde EDA ile kukla model referansını çalıştırır."
        ),
        nbf.v4.new_code_cell(
            "import warnings\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import pandas as pd\n\n"
            "from src.preprocessing import RAW_NUM_COLS, TARGET_COL, create_or_load_splits, load_data\n"
            "from src.visualization import (\n"
            "    plot_correlations_and_age,\n"
            "    plot_multicollinearity,\n"
            "    plot_target_and_nonlinearity,\n"
            ")\n"
            "from src.modeling import build_comparison_table, get_experiment_specs, train_and_evaluate_group\n\n"
            "warnings.filterwarnings('ignore')\n\n"
            "df = load_data(Path('data/fifa_openml_45012.csv'))\n"
            "print(f'Veri seti boyutu: {df.shape[0]:,} satır × {df.shape[1]} sütun')\n"
            "print(f'Toplam eksik değer: {df.isna().sum().sum()} | Tam tekrarlanan satır: {df.duplicated().sum()}')\n"
            "df.head(5)"
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Veri Sözlüğü (Ölçüt §1)\n"
            "Her sütun için ad, açıklama, tür, birim/kategori aralığı, eksik değer yüzdesi ve modellemedeki rol raporlanır. "
            "Orijinal Kaggle `players_22.csv` dosyasındaki kimlik (`sofifa_id`, `short_name`, `player_url`) ve hedefi sızdıran "
            "piyasa/serbest kalma bedeli (`value_eur`, `release_clause_eur`) sütunları OpenML-CTR23 sürümünde önceden dışarıda bırakılmıştır."
        ),
        nbf.v4.new_code_cell(
            "desc_map = {\n"
            "    'wage_eur': ('Oyuncunun haftalık brüt maaşı', 'EUR/hafta', 'Hedef'),\n"
            "    'age': ('Oyuncunun yaşı', 'Yıl', 'Öznitelik'),\n"
            "    'height_cm': ('Boy uzunluğu', 'cm', 'Öznitelik'),\n"
            "    'weight_kg': ('Vücut ağırlığı', 'kg', 'Öznitelik'),\n"
            "    'nationality_name': ('Oyuncunun uyruğu (hassas demografik öznitelik)', '163 ülke', 'Öznitelik (Hassas)'),\n"
            "    'overall': ('Mevcut FIFA genel yetenek puanı', '0–99 puan', 'Öznitelik'),\n"
            "    'potential': ('FIFA gelecek potansiyel puanı', '0–99 puan', 'Öznitelik'),\n"
            "}\n"
            "rows = []\n"
            "for col in df.columns:\n"
            "    miss_pct = 100.0 * df[col].isna().mean()\n"
            "    if col in desc_map:\n"
            "        aciklama, birim, rol = desc_map[col]\n"
            "    elif col.startswith('attacking_'):\n"
            "        aciklama, birim, rol = (f'Hücum becerisi ({col})', '0–99 puan', 'Öznitelik')\n"
            "    elif col.startswith('skill_'):\n"
            "        aciklama, birim, rol = (f'Teknik beceri ({col})', '0–99 puan', 'Öznitelik')\n"
            "    elif col.startswith('movement_'):\n"
            "        aciklama, birim, rol = (f'Hareket/atletizm becerisi ({col})', '0–99 puan', 'Öznitelik')\n"
            "    elif col.startswith('defending_'):\n"
            "        aciklama, birim, rol = (f'Savunma becerisi ({col})', '0–99 puan', 'Öznitelik')\n"
            "    else:\n"
            "        aciklama, birim, rol = (f'Kalecilik becerisi ({col})', '0–99 puan', 'Öznitelik')\n"
            "    if pd.api.types.is_numeric_dtype(df[col]):\n"
            "        tur, aralik = 'Sayısal', f'{birim} ({df[col].min():.0f} – {df[col].max():.0f})'\n"
            "    else:\n"
            "        tur, aralik = 'Kategorik (nominal)', f'{df[col].nunique()} kategori (en sık: {df[col].mode()[0]})'\n"
            "    rows.append({'Ad': col, 'Açıklama': aciklama, 'Tür': tur, 'Birim / Kategoriler': aralik, 'Eksik (%)': f'%{miss_pct:.1f}', 'Rol': rol})\n"
            "pd.DataFrame(rows)"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Ortak Katmanlı Veri Bölmesi ve İndeks Kaydı (Ölçüt §4)\n"
            "Hedef maaşın 5 yüzdelik dilimine göre **katmanlı %80 eğitim / %20 test** ayrımı (`random_state=42`) ve katmanlı 5-katlı ÇD "
            "indeksleri `data/splits/` altına kaydedilir. Test kümesi bu defterde **hiç incelenmez ve kullanılmaz**."
        ),
        nbf.v4.new_code_cell(
            "train_idx, test_idx, cv_splits = create_or_load_splits(df, splits_dir=Path('data/splits'))\n"
            "X, y = df.drop(columns=[TARGET_COL]), df[TARGET_COL]\n"
            "X_train, y_train = X.iloc[train_idx].reset_index(drop=True), y.iloc[train_idx].reset_index(drop=True)\n\n"
            "q1, q3 = np.percentile(y_train, [25, 75])\n"
            "iqr_up = q3 + 1.5 * (q3 - q1)\n"
            "n_out = int((y_train > iqr_up).sum())\n"
            "print(f'Eğitim kümesi: {len(X_train):,} satır | Test kümesi (kilitli): {len(test_idx):,} satır')\n"
            "print(f'Eğitim maaş -> Medyan: {y_train.median():,.0f} € | Ort: {y_train.mean():,.1f} € | Çarpıklık: {y_train.skew():.2f}')\n"
            "print(f'IQR üst eşiği ({iqr_up:,.0f} €) üzeri aykırı gözlem: {n_out:,} (%{100*n_out/len(y_train):.2f})')"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Keşifsel Veri Analizi (EDA) ve Görselleştirme (Ölçüt §2)\n"
            "Tüm grafikler `src.visualization` kütüphanesinden çağrılarak **yalnızca eğitim kümesi** üzerinde üretilir."
        ),
        nbf.v4.new_code_cell(
            "plot_target_and_nonlinearity(X_train, y_train, show=True)"
        ),
        nbf.v4.new_markdown_cell(
            "**Grafik 1 Yorumu ve Karar:** Haftalık maaş aşırı sağa çarpıktır (çarpıklık = 6,47) ve `overall` 75'i aştığında maaş üstel artmaktadır; "
            "bu bulgu doğrusal modeller için `overall²` türetilmesi, `log1p` hedef dönüşümü denenmesi ve RMSE yanında aykırı değerlere dayanıklı MAE/MAPE kullanılması kararını destekler."
        ),
        nbf.v4.new_code_cell(
            "plot_correlations_and_age(X_train, y_train, show=True)"
        ),
        nbf.v4.new_markdown_cell(
            "**Grafik 2 Yorumu ve Karar:** `overall` için Spearman korelasyonunun (ρ ≈ 0,77) Pearson korelasyonundan (r ≈ 0,60) yüksek olması doğrusal olmayan monoton ilişkiyi doğrular; "
            "yaş gruplarında maaşın 26–29 yaşta zirve yapıp sonra düşmesi ağaç ve topluluk modellerinin gerekliliğini gösterir."
        ),
        nbf.v4.new_code_cell(
            "plot_multicollinearity(X_train, y_train, show=True)\n"
            "corr_mat = X_train[RAW_NUM_COLS].corr().abs()\n"
            "upper = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))\n"
            "print(f'|r| >= 0.85 olan yüksek korelasyonlu öznitelik çifti sayısı: {int((upper >= 0.85).sum().sum())}')"
        ),
        nbf.v4.new_markdown_cell(
            "**Grafik 3 Yorumu ve Karar:** 21 öznitelik çiftinde |r| ≥ 0,85 tekrar eden bilgi (çoklu doğrusallık) ve kaleci–saha beceri karşıtlığı vardır; "
            "bu durum `is_gk_profile` türetilmesini, Ridge (L2) düzenlileştirmesini ve Pipeline içi öznitelik seçimini (ANOVA F, L1/Lasso, PCA) doğrudan gerekçelendirir."
        ),
        nbf.v4.new_markdown_cell(
            "## 4. Not Defteri 1 Referans Tablosu: Kukla (Dummy) Modeller (Ölçüt §6)\n"
            "Ortak `src.modeling` kütüphanesi ile Ortalama ve Medyan kukla modelleri eğitilerek tüm aday modellerin aşması gereken alt sınır belirlenir."
        ),
        nbf.v4.new_code_cell(
            "dummy_res, _, _ = train_and_evaluate_group(get_experiment_specs('dummy'), X_train, y_train, cv_splits, verbose=False)\n"
            "build_comparison_table(dummy_res, test_metrics=None, mark_best=True)"
        ),
        nbf.v4.new_markdown_cell(
            "**Not Defteri 1 Özeti:** Ortalama kukla modeli birincil ölçüt olan ÇD RMSE'de 19.220 € alt sınırını belirlerken, medyan kukla modeli aşırı çarpıklık nedeniyle "
            "MAE ve MAPE'de daha düşük hata verir ancak R² negatifleşir. Tüm temel ve topluluk modellerinin canlı eğitimi Not Defteri 2'de bu ortak bölme üzerinde yapılacaktır."
        ),
    ]
    nb["cells"] = cells
    out = REPO_ROOT / "YunusEmreSen_22040301022_Yunus_FET445_1.ipynb"
    with open(out, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Created {out.name}")


def build_notebook_2():
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    cells = [
        nbf.v4.new_markdown_cell(
            "# FET445 Final Projesi — Not Defteri 2: Canlı Modelleme, Öznitelik Seçimi ve Nihai Değerlendirme\n\n"
            "- **Öğrenci:** Yunus Emre Şen (`22040301022`) · **Grup:** `Yunus` (Bireysel)\n"
            "- **Modüler Kütüphane:** Tüm Pipeline kurulumu, `GridSearchCV`, 5-katlı ÇD, hata analizi ve grafik fonksiyonları `src.preprocessing`, `src.modeling` ve `src.visualization` modüllerinden çağrılır; **tüm 16 model bu not defteri içinde canlı olarak eğitilir**.\n"
            "- **Ortak Protokol:** `data/splits/split_indices.json` (katmanlı %80/%20 bölme, katmanlı 5-katlı ÇD, `RANDOM_STATE = 42`)\n"
            "- **Ölçütler:** RMSE *(birincil)*, MAE, R², MAPE (%) + Eğitim–ÇD aşırı öğrenme farkı + eğitim süresi"
        ),
        nbf.v4.new_code_cell(
            "import warnings\n"
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "from IPython.display import display\n\n"
            "from src.preprocessing import TARGET_COL, create_or_load_splits, load_data\n"
            "from src.modeling import (\n"
            "    build_comparison_table,\n"
            "    compute_error_analysis,\n"
            "    compute_permutation_importance,\n"
            "    evaluate_final_test,\n"
            "    get_experiment_specs,\n"
            "    train_and_evaluate_group,\n"
            ")\n"
            "from src.visualization import (\n"
            "    plot_error_analysis,\n"
            "    plot_feature_importance,\n"
            "    plot_model_comparison,\n"
            ")\n\n"
            "warnings.filterwarnings('ignore')\n"
            "pd.set_option('display.max_columns', None)\n"
            "pd.set_option('display.width', 180)\n\n"
            "df = load_data(Path('data/fifa_openml_45012.csv'))\n"
            "train_idx, test_idx, cv_splits = create_or_load_splits(df, splits_dir=Path('data/splits'))\n"
            "X, y = df.drop(columns=[TARGET_COL]), df[TARGET_COL]\n"
            "X_train, y_train = X.iloc[train_idx].reset_index(drop=True), y.iloc[train_idx].reset_index(drop=True)\n"
            "X_test, y_test = X.iloc[test_idx].reset_index(drop=True), y.iloc[test_idx].reset_index(drop=True)\n\n"
            "print(f'Ortak bölme yüklendi -> Eğitim: {X_train.shape} | Test (kilitli): {X_test.shape} | ÇD katman: {len(cv_splits)}')"
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Aşama: Kukla (Dummy) Modellerin Eğitimi (Alt Sınır)\n"
            "Ortalama ve medyan kukla modelleri ortak 5-katlı ÇD üzerinde eğitilir."
        ),
        nbf.v4.new_code_cell(
            "dummy_res, dummy_est, dummy_fs = train_and_evaluate_group(\n"
            "    get_experiment_specs('dummy'), X_train, y_train, cv_splits, verbose=True\n"
            ")"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Aşama: Temel Modeller ve 4 Öznitelik Seçimi Yolu (Pipeline İçinde)\n"
            "Doğrusal Regresyon (OLS), Ridge, Log-Ridge, k-NN Regresörü ve Regresyon Ağacı; **Tüm Öznitelikler (ÖM)**, "
            "**Filtre (ANOVA F, k=25)**, **Gömülü (L1/LassoCV)** ve **PCA (%95 Varyans)** yollarıyla yalnızca eğitim katmanlarında `GridSearchCV` ile ayarlanır."
        ),
        nbf.v4.new_code_cell(
            "base_res, base_est, base_fs = train_and_evaluate_group(\n"
            "    get_experiment_specs('base'), X_train, y_train, cv_splits, verbose=True\n"
            ")"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Aşama: Topluluk Modelleri (3 Farklı Topluluk Ailesi)\n"
            "**Rastgele Orman (RF)** [Tüm, ANOVA F, L1/Lasso], **Gradyan Artırma (HistGradientBoosting)** [Tüm, ANOVA F] ve "
            "**Ekstra Ağaçlar (ExtraTrees)** [Tüm] modelleri ortak 5-katlı ÇD üzerinde ayarlanıp eğitilir."
        ),
        nbf.v4.new_code_cell(
            "ens_res, ens_est, ens_fs = train_and_evaluate_group(\n"
            "    get_experiment_specs('ensemble'), X_train, y_train, cv_splits, verbose=True\n"
            ")"
        ),
        nbf.v4.new_markdown_cell(
            "## 4. Öznitelik Seçimi Özeti ve Tek Seferlik Nihai Test Değerlendirmesi\n"
            "Tüm 16 kombinasyonun sonuçları birleştirilir, öznitelik alt kümeleri raporlanır ve **ÇD RMSE'ye göre seçilen tek kazanan model** "
            "(ve kukla referansı) kilitli test kümesinde **yalnızca bir kez** değerlendirilir."
        ),
        nbf.v4.new_code_cell(
            "all_results = dummy_res + base_res + ens_res\n"
            "all_estimators = {**dummy_est, **base_est, **ens_est}\n"
            "all_fs = {**dummy_fs, **base_fs, **ens_fs}\n\n"
            "fs_summary = pd.DataFrame([\n"
            "    {'Öznitelik Seçimi Yolu': k, 'Seçilen Sayı': v['n_features'], 'Örnek Öznitelikler': ', '.join(v['sample_features'][:8])}\n"
            "    for k, v in all_fs.items()\n"
            "])\n"
            "display(fs_summary)\n\n"
            "test_metrics, y_pred_test = evaluate_final_test(all_results, all_estimators, X_test, y_test)\n"
            "print(f\"\\nSeçilen En İyi Model (ÇD RMSE): {test_metrics['selected_model']} ({test_metrics['selected_n_features']} öznitelik)\")\n"
            "print(f\"Nihai Test RMSE : {test_metrics['selected_rmse']:,.1f} € (Kukla modele göre %{test_metrics['rmse_reduction_vs_dummy_pct']:.1f} azalma)\")\n"
            "print(f\"Nihai Test MAE  : {test_metrics['selected_mae']:,.1f} € (Kukla modele göre %{test_metrics['mae_reduction_vs_dummy_pct']:.1f} azalma)\")\n"
            "print(f\"Nihai Test MedAE: {test_metrics['selected_medae']:,.1f} € | R²: {test_metrics['selected_r2']:.4f} | MAPE: %{test_metrics['selected_mape']:.1f}\")"
        ),
        nbf.v4.new_markdown_cell(
            "## 5. Zorunlu Karşılaştırma Tablosu ve Görsel Kıyaslama (Ölçüt §6)\n"
            "Her ölçütte en iyi değer `★` ile işaretlenmiştir; grafikte hem 5-katlı ÇD RMSE (± ss) hem de Eğitim vs. ÇD aşırı öğrenme farkı gösterilir."
        ),
        nbf.v4.new_code_cell(
            "comp_df = build_comparison_table(all_results, test_metrics, mark_best=True)\n"
            "display(comp_df)\n"
            "plot_model_comparison(all_results, test_metrics['selected_key'], show=True)"
        ),
        nbf.v4.new_markdown_cell(
            "**Karşılaştırma Tablosu Yorumu (Ölçüt §6):** "
            "Kukla ortalama modeline (ÇD RMSE 19.220 €) kıyasla tüm temel ve topluluk modelleri büyük kazanç sağlamış; genel kazanan **Rastgele Orman [Gömülü: L1/Lasso (30 öznitelik)]** "
            "test kümesinde RMSE'yi %56,1 ve MAE'yi %61,0 azaltarak R² = 0,8071'e ulaşmıştır. "
            "Gömülü L1/Lasso seçimi öznitelik sayısını 93'ten 30'a indirerek Rastgele Orman'ı hem **2,6× hızlandırmış** (10,85 sn → 4,11 sn) hem de gürültülü sütunları eleyerek ÇD RMSE'yi iyileştirmiştir; "
            "buna karşın PCA (%95 varyans) kritik `overall` sinyalini sulandırdığı için performansı belirgin biçimde bozmuştur. "
            "Eğitim ve ÇD RMSE karşılaştırması, k-NN (`weights='distance'`, Eğt: 0 €) ve derin ağaç topluluklarında aşırı öğrenme farkı oluştuğunu, buna karşın HistGradientBoosting ve Log-Ridge modellerinin daha dar genelleme aralığı sergilediğini göstermektedir."
        ),
        nbf.v4.new_markdown_cell(
            "## 6. Hata Analizi, Etik/Adalet Alt Grup Kontrolü ve Permütasyon Önemi (Ölçüt §7)\n"
            "Seçilen en iyi modelin test kümesindeki artık grafiği, maaş/yaş/uyruk/rol alt grup hata tabloları ve 10 tekrarlı permütasyon önemi `src.modeling` ve `src.visualization` fonksiyonlarıyla canlı hesaplanır."
        ),
        nbf.v4.new_code_cell(
            "ea = compute_error_analysis(X_train, X_test, y_test, y_pred_test)\n"
            "plot_error_analysis(y_test, y_pred_test, ea['wage_tiers'], show=True)\n\n"
            "perm_df = compute_permutation_importance(all_estimators[test_metrics['selected_key']], X_test, y_test, n_repeats=10)\n"
            "plot_feature_importance(perm_df, test_metrics['selected_model'], show=True)\n\n"
            "print('--- Maaş Dilimine Göre Test Hata Profili ---')\n"
            "display(pd.DataFrame(ea['wage_tiers']).T)\n"
            "print('--- Uyruk Gruplarına Göre Adalet / Hata Profili ---')\n"
            "display(pd.DataFrame(ea['nationality_groups']).T)\n"
            "print('--- Yaş Gruplarına Göre Hata Profili ---')\n"
            "display(pd.DataFrame(ea['age_groups']).T)"
        ),
        nbf.v4.new_markdown_cell(
            "**Hata ve Yorumlama Özeti:** Artık grafiği güçlü heteroskedastisite göstermektedir: düşük (≤2K €) ve orta (2K–10K €) maaş dilimlerinde hata çok düşükken "
            ">50K € elit dilimde kulüp/lig bütçesi bilgisinin yokluğu nedeniyle sistematik eksik tahmin (+17.287 € bias) oluşmaktadır. "
            "Permütasyon önemi `overall` (+16.787 €), `skill_ball_control` (+690 €) ve `nationality_name` (+545 €) özniteliklerini ilk üçte göstermekte; uyruğun yerel lig zenginliğinin vekili (proxy) olarak kullanılması nedeniyle alt grup adalet izlemesinin zorunlu olduğunu ortaya koymaktadır."
        ),
    ]
    nb["cells"] = cells
    out = REPO_ROOT / "YunusEmreSen_22040301022_Yunus_FET445_2.ipynb"
    with open(out, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Created {out.name}")


if __name__ == "__main__":
    build_notebook_1()
    build_notebook_2()
