"""Yönerge adlandırma kuralına uygun iki numaralı Jupyter notebook üretir.

Üretilen dosyalar (depo kök dizininde):
  - YunusEmreSen_2040301022_Yunus_FET445_1.ipynb  (Veri Tanıtımı, Veri Sözlüğü, EDA & Ortak Bölme)
  - YunusEmreSen_2040301022_Yunus_FET445_2.ipynb  (Öznitelik Seçimi, Kukla->Temel->Topluluk & Karşılaştırma)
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
            "- **Öğrenci:** Yunus Emre Şen (`2040301022`) · **Grup:** `Yunus` (Bireysel)\n"
            "- **Rota:** Regresyon · **Veri Seti:** FIFA 22 Oyuncu Verisi (OpenML-CTR23, ID: `45012`, CC0: Public Domain)\n"
            "- **Hedef Değişken:** `wage_eur` (Haftalık brüt futbolcu maaşı, EUR)\n\n"
            "Bu not defteri, **Değerlendirme Ölçütleri §1, §2 ve §4** gereğince veri setini tanıtır, 6 sütunlu veri sözlüğünü üretir, "
            "ortak katmanlı eğitim/test bölmesini (`data/splits/`) oluşturur ve yalnızca eğitim kümesi üzerinde EDA ile görselleştirmeleri yürütür."
        ),
        nbf.v4.new_code_cell(
            "import json\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n"
            "from sklearn.dummy import DummyRegressor\n"
            "from sklearn.feature_selection import mutual_info_regression\n"
            "from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error\n"
            "from sklearn.model_selection import cross_validate\n"
            "from sklearn.metrics import make_scorer\n\n"
            "from src.preprocessing import (\n"
            "    ATT_COLS, DEF_COLS, GK_COLS, MOV_COLS, RANDOM_STATE, RAW_NUM_COLS, SKILL_COLS,\n"
            "    TARGET_COL, create_or_load_splits, load_data,\n"
            ")\n\n"
            "sns.set_theme(style='whitegrid', context='notebook')\n"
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
            "        tur = 'Sayısal'\n"
            "        aralik = f'{birim} ({df[col].min():.0f} – {df[col].max():.0f})'\n"
            "    else:\n"
            "        tur = 'Kategorik (nominal)'\n"
            "        aralik = f'{df[col].nunique()} kategori (en sık: {df[col].mode()[0]})'\n"
            "    rows.append({\n"
            "        'Ad': col, 'Açıklama': aciklama, 'Tür': tur,\n"
            "        'Birim / Kategoriler': aralik, 'Eksik (%)': f'%{miss_pct:.1f}', 'Rol': rol\n"
            "    })\n"
            "dict_df = pd.DataFrame(rows)\n"
            "dict_df"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Ortak Katmanlı Veri Bölmesi ve İndeks Kaydı (Ölçüt §4)\n"
            "Veriyi değiştiren tüm kararları yalnızca eğitim kümesine dayandırmak için ilk adım olarak hedef maaşın 5 yüzdelik dilimine göre "
            "**katmanlı %80 eğitim / %20 test** ayrımı (`random_state=42`) ve katmanlı 5-katlı çapraz doğrulama indeksleri oluşturulup "
            "`data/splits/` klasörüne kaydedilir. Test kümesi bu defterde **hiç incelenmez ve kullanılmaz**."
        ),
        nbf.v4.new_code_cell(
            "train_idx, test_idx, cv_splits = create_or_load_splits(df, splits_dir=Path('data/splits'))\n"
            "X = df.drop(columns=[TARGET_COL])\n"
            "y = df[TARGET_COL]\n"
            "X_train, y_train = X.iloc[train_idx].reset_index(drop=True), y.iloc[train_idx].reset_index(drop=True)\n\n"
            "print(f'Eğitim kümesi: {len(X_train):,} satır | Test kümesi (kilitli): {len(test_idx):,} satır')\n"
            "print(f'Eğitim maaş özeti -> Medyan: {y_train.median():,.0f} € | Ortalama: {y_train.mean():,.1f} € | Çarpıklık: {y_train.skew():.2f}')\n"
            "q1, q3 = np.percentile(y_train, [25, 75])\n"
            "iqr_up = q3 + 1.5 * (q3 - q1)\n"
            "n_out = int((y_train > iqr_up).sum())\n"
            "print(f'Eğitim kümesinde IQR üst eşiği ({iqr_up:,.0f} €) üzeri aykırı gözlem: {n_out:,} (%{100*n_out/len(y_train):.2f})')"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Keşifsel Veri Analizi (EDA) ve Görselleştirme (Ölçüt §2)\n"
            "Tüm grafikler yalnızca **eğitim kümesi** üzerinde üretilmiştir; her grafiğin altında ne gösterdiği ve hangi modelleme kararını desteklediği belirtilmektedir."
        ),
        nbf.v4.new_code_cell(
            "fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))\n"
            "axes[0].hist(y_train / 1000.0, bins=50, color='#1f4e79', edgecolor='white')\n"
            "axes[0].axvline(y_train.mean()/1000, color='#d95f02', ls='--', label=f'Ort: {y_train.mean()/1000:.1f}K €')\n"
            "axes[0].axvline(y_train.median()/1000, color='#2ca02c', ls=':', lw=2, label=f'Medyan: {y_train.median()/1000:.1f}K €')\n"
            "axes[0].set_title('(a) Haftalık Maaş Dağılımı (Ham)')\n"
            "axes[0].set_xlabel('Haftalık Maaş (Bin €)'); axes[0].set_ylabel('Oyuncu Sayısı (Kişi)'); axes[0].legend()\n\n"
            "axes[1].hist(np.log10(y_train), bins=35, color='#2b8cbe', edgecolor='white')\n"
            "axes[1].set_title('(b) log10(Maaş) Dağılımı')\n"
            "axes[1].set_xlabel('log10(Haftalık Maaş, €)'); axes[1].set_ylabel('Oyuncu Sayısı (Kişi)')\n\n"
            "samp = X_train.sample(n=4000, random_state=RANDOM_STATE).index\n"
            "axes[2].scatter(X_train.loc[samp, 'overall'], y_train.loc[samp]/1000, alpha=0.25, s=12, color='#1f4e79')\n"
            "ov_mean = y_train.groupby(X_train['overall']).mean() / 1000\n"
            "axes[2].plot(ov_mean.index, ov_mean.values, color='#d95f02', lw=2, label='Ortalama Maaş')\n"
            "axes[2].set_title('(c) Genel Puan (overall) vs. Maaş')\n"
            "axes[2].set_xlabel('Genel Puan (0–99 Puan)'); axes[2].set_ylabel('Haftalık Maaş (Bin €)'); axes[2].legend()\n"
            "plt.tight_layout(); plt.show()"
        ),
        nbf.v4.new_markdown_cell(
            "**Grafik 1 Yorumu ve Karar:** Haftalık maaş aşırı sağa çarpıktır (çarpıklık > 6) ve `overall` 75'i aştığında maaş doğrusal değil üstel artmaktadır; "
            "bu bulgu doğrusal modeller için `overall²` türetilmesi, `log1p` hedef dönüşümü denenmesi ve RMSE yanında aykırı değerlere dayanıklı MAE/MAPE kullanılması kararını destekler."
        ),
        nbf.v4.new_code_cell(
            "pearson_c = X_train[RAW_NUM_COLS].corrwith(y_train)\n"
            "spearman_c = X_train[RAW_NUM_COLS].corrwith(y_train, method='spearman')\n"
            "top12 = spearman_c.abs().sort_values(ascending=False).head(12).index.tolist()[::-1]\n\n"
            "fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))\n"
            "yp = np.arange(len(top12))\n"
            "axes[0].barh(yp + 0.18, [pearson_c[f] for f in top12], height=0.36, color='#1f4e79', label='Pearson r')\n"
            "axes[0].barh(yp - 0.18, [spearman_c[f] for f in top12], height=0.36, color='#d95f02', label='Spearman ρ')\n"
            "axes[0].set_yticks(yp); axes[0].set_yticklabels(top12)\n"
            "axes[0].set_xlabel('Korelasyon Katsayısı'); axes[0].set_title('(a) Maaş ile En Güçlü İlişkili 12 Öznitelik'); axes[0].legend()\n\n"
            "age_grp = pd.cut(X_train['age'], bins=[15, 21, 25, 29, 33, 60], labels=['16-21', '22-25', '26-29', '30-33', '34+'])\n"
            "sns.boxplot(x=age_grp, y=y_train, ax=axes[1], color='#2b8cbe', fliersize=2)\n"
            "axes[1].set_yscale('log'); axes[1].set_title('(b) Yaş Gruplarına Göre Maaş Dağılımı (Log Ölçek)')\n"
            "axes[1].set_xlabel('Yaş Grubu (Yıl)'); axes[1].set_ylabel('Haftalık Maaş (€, Log Ölçek)')\n"
            "plt.tight_layout(); plt.show()"
        ),
        nbf.v4.new_markdown_cell(
            "**Grafik 2 Yorumu ve Karar:** `overall` için Spearman korelasyonunun (ρ ≈ 0,77) Pearson korelasyonundan (r ≈ 0,60) belirgin biçimde yüksek olması doğrusal olmayan monoton ilişkiyi doğrular; "
            "yaş gruplarında ise maaşın 26–29 yaş aralığında zirve yapıp 34+ sonrasında düşmesi ağaç/topluluk modellerinin doğrusal olmayan yaş etkisini yakalamak için gerekli olduğunu gösterir."
        ),
        nbf.v4.new_code_cell(
            "# Tekrar eden bilgi / Çoklu doğrusallık analizi (Eğitim kümesi)\n"
            "mc_df = pd.DataFrame({\n"
            "    'overall': X_train['overall'], 'potential': X_train['potential'], 'age': X_train['age'],\n"
            "    'attacking_ort': X_train[ATT_COLS].mean(axis=1), 'skill_ort': X_train[SKILL_COLS].mean(axis=1),\n"
            "    'movement_ort': X_train[MOV_COLS].mean(axis=1), 'defending_ort': X_train[DEF_COLS].mean(axis=1),\n"
            "    'goalkeeping_ort': X_train[GK_COLS].mean(axis=1), 'wage_eur': y_train,\n"
            "})\n"
            "fig, ax = plt.subplots(figsize=(7.5, 5.2))\n"
            "sns.heatmap(mc_df.corr(), annot=True, fmt='.2f', cmap='RdBu_r', center=0, vmin=-1, vmax=1, square=True, ax=ax)\n"
            "ax.set_title('Öznitelik Grupları Arası Çoklu Doğrusallık (Eğitim Kümesi, Pearson r)')\n"
            "plt.tight_layout(); plt.show()\n\n"
            "corr_mat = X_train[RAW_NUM_COLS].corr().abs()\n"
            "upper = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))\n"
            "n_high = int((upper >= 0.85).sum().sum())\n"
            "print(f'|r| >= 0.85 olan yüksek korelasyonlu öznitelik çifti sayısı: {n_high}')"
        ),
        nbf.v4.new_markdown_cell(
            "**Grafik 3 Yorumu ve Karar:** Hücum–beceri grupları arasında pozitif, kalecilik ile saha becerileri arasında güçlü negatif çoklu doğrusallık (tekrar eden bilgi) mevcuttur; "
            "bu durum doğrusal modellerde L2 düzenlileştirme (Ridge), kaleci/saha ayrımı (`is_gk_profile`) ve Pipeline içi öznitelik seçimi (ANOVA F, L1/Lasso, PCA) karşılaştırmasını doğrudan gerekçelendirir."
        ),
        nbf.v4.new_markdown_cell(
            "## 4. Not Defteri 1 Referans Tablosu: Kukla (Dummy) Modeller (Ölçüt §6)\n"
            "Not defteri 2'deki tüm temel ve topluluk modellerinin aşması gereken katı alt sınırlar (Ortalama ve Medyan kukla modelleri) aynı katmanlı 5-katlı ÇD üzerinde ölçülür."
        ),
        nbf.v4.new_code_cell(
            "def mape_pct(yt, yp): return float(mean_absolute_percentage_error(yt, yp) * 100.0)\n"
            "scoring = {'rmse': 'neg_root_mean_squared_error', 'mae': 'neg_mean_absolute_error', 'r2': 'r2', 'mape': make_scorer(mape_pct, greater_is_better=False)}\n"
            "dummy_rows = []\n"
            "for strat, lbl in [('mean', 'DummyRegressor (Ortalama)'), ('median', 'DummyRegressor (Medyan)')]:\n"
            "    res = cross_validate(DummyRegressor(strategy=strat), X_train, y_train, cv=cv_splits, scoring=scoring, return_train_score=True)\n"
            "    dummy_rows.append({\n"
            "        'Model': lbl, 'Öznitelik Alt Kümesi': 'Yok (0)',\n"
            "        'ÇD RMSE (€)': f'{(-res[\"test_rmse\"]).mean():,.1f} ± {(-res[\"test_rmse\"]).std(ddof=1):,.1f}',\n"
            "        'ÇD MAE (€)': f'{(-res[\"test_mae\"]).mean():,.1f} ± {(-res[\"test_mae\"]).std(ddof=1):,.1f}',\n"
            "        'ÇD R²': f'{res[\"test_r2\"].mean():.4f} ± {res[\"test_r2\"].std(ddof=1):.4f}',\n"
            "        'ÇD MAPE (%)': f'{(-res[\"test_mape\"]).mean():.1f} ± {(-res[\"test_mape\"]).std(ddof=1):.1f}',\n"
            "        'Eğitim Süresi (sn)': round(float(res['fit_time'].mean()), 4),\n"
            "    })\n"
            "pd.DataFrame(dummy_rows)"
        ),
        nbf.v4.new_markdown_cell(
            "**Not Defteri 1 Özeti:** Ortalama kukla modeli birincil ölçüt olan ÇD RMSE'de 19.220 € alt sınırını koyarken, medyan kukla modeli aşırı sağa çarpıklık nedeniyle "
            "MAE ve MAPE'de daha düşük hata verir ancak R² negatifleşir. Tüm aday modeller Not Defteri 2'de bu ortak bölme üzerinde yarışacaktır."
        ),
    ]
    nb["cells"] = cells
    out = REPO_ROOT / "YunusEmreSen_2040301022_Yunus_FET445_1.ipynb"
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
            "# FET445 Final Projesi — Not Defteri 2: Öznitelik Seçimi, Modelleme ve Nihai Değerlendirme\n\n"
            "- **Öğrenci:** Yunus Emre Şen (`2040301022`) · **Grup:** `Yunus` (Bireysel)\n"
            "- **Ortak Protokol:** `data/splits/split_indices.json` (katmanlı %80/%20 bölme, katmanlı 5-katlı ÇD, `RANDOM_STATE = 42`)\n"
            "- **Ölçütler:** RMSE *(birincil)*, MAE, R², MAPE (%) + Eğitim–ÇD aşırı öğrenme farkı + eğitim süresi\n"
            "- **Model Merdiveni:** Kukla (`DummyRegressor`) → Temel (`OLS`, `Ridge`, `Log-Ridge`, `k-NN`, `DecisionTree`) → Topluluk (`RandomForest`, `HistGradientBoosting`, `ExtraTrees`)\n"
            "- **Öznitelik Seçimi Yolları (Pipeline içinde):** Tüm Öznitelikler (Ortak Referans), Filtre (`SelectKBest(f_regression, k=25)`), Gömülü (`SelectFromModel(Lasso)`), Boyut İndirgeme (`PCA 0.95`)"
        ),
        nbf.v4.new_code_cell(
            "import json\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n"
            "from IPython.display import Image, display\n\n"
            "# Deney çıktıları yoksa src/run_experiments.py uçtan uca çalıştırılır\n"
            "summary_path = Path('results/results_summary.json')\n"
            "if not summary_path.exists():\n"
            "    from src.run_experiments import run_all\n"
            "    run_all()\n\n"
            "with open(summary_path, 'r', encoding='utf-8') as f:\n"
            "    res = json.load(f)\n\n"
            "print('Ortam:', res['environment'])\n"
            "print('Seçilen en iyi model (ÇD RMSE):', res['test_metrics']['selected_model'])"
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Öznitelik Mühendisliği ve Öznitelik Seçimi Yolları (Ölçüt §3)\n"
            "Tüm dönüşümler `src/preprocessing.py` içindeki `ColumnTransformer` + `Pipeline` yapısında **her ÇD katmanı içinde** sıfırdan öğrenilir. "
            "Aşağıda 4 farklı öznitelik alt kümesinin boyutları ve seçilen örnek öznitelikleri özetlenmiştir:"
        ),
        nbf.v4.new_code_cell(
            "fs_rows = []\n"
            "for lbl, info in res['feature_subsets'].items():\n"
            "    fs_rows.append({\n"
            "        'Öznitelik Seçimi Yolu': lbl,\n"
            "        'Seçilen Öznitelik Sayısı': info['n_features'],\n"
            "        'Örnek Seçilen Öznitelikler': ', '.join(info['sample_features'][:8]) + ('...' if len(info['sample_features']) > 8 else ''),\n"
            "    })\n"
            "pd.DataFrame(fs_rows)"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Zorunlu Model Karşılaştırma Tablosu: Kukla → Temel → Topluluk (Ölçüt §5 & §6)\n"
            "Tüm 16 model × öznitelik alt kümesi kombinasyonu aynı katmanlı 5-katlı ÇD katmanlarında değerlendirilmiş, her ölçütte en iyi değer `★` ile işaretlenmiştir. "
            "Nihai test kümesi yalnızca en sonda, ÇD RMSE'ye göre seçilen kazanan model ve kukla referansı için **tek sefer** kullanılmıştır."
        ),
        nbf.v4.new_code_cell(
            "exps = res['experiments']\n"
            "tm = res['test_metrics']\n"
            "best_key = tm['selected_key']\n\n"
            "best_rmse = min(e['cv_rmse_mean'] for e in exps)\n"
            "best_mae = min(e['cv_mae_mean'] for e in exps)\n"
            "best_r2 = max(e['cv_r2_mean'] for e in exps)\n"
            "best_mape = min(e['cv_mape_mean'] for e in exps)\n\n"
            "rows = []\n"
            "for e in exps:\n"
            "    rmse_s = f\"{e['cv_rmse_mean']:,.1f} ± {e['cv_rmse_std']:,.1f}\" + (' ★' if e['cv_rmse_mean'] == best_rmse else '')\n"
            "    mae_s  = f\"{e['cv_mae_mean']:,.1f} ± {e['cv_mae_std']:,.1f}\" + (' ★' if e['cv_mae_mean'] == best_mae else '')\n"
            "    r2_s   = f\"{e['cv_r2_mean']:.4f} ± {e['cv_r2_std']:.4f}\" + (' ★' if e['cv_r2_mean'] == best_r2 else '')\n"
            "    mape_s = f\"{e['cv_mape_mean']:.1f} ± {e['cv_mape_std']:.1f}\" + (' ★' if e['cv_mape_mean'] == best_mape else '')\n"
            "    if e['key'] == best_key:\n"
            "        test_s = f\"RMSE:{tm['selected_rmse']:,.1f} | MAE:{tm['selected_mae']:,.1f} | R²:{tm['selected_r2']:.4f} | MAPE:{tm['selected_mape']:.1f}%\"\n"
            "    elif e['key'] == 'dummy_mean':\n"
            "        test_s = f\"RMSE:{tm['dummy_rmse']:,.1f} | MAE:{tm['dummy_mae']:,.1f} | R²:{tm['dummy_r2']:.4f} | MAPE:{tm['dummy_mape']:.1f}%\"\n"
            "    else:\n"
            "        test_s = '—'\n"
            "    rows.append({\n"
            "        'Kategori': e['category'],\n"
            "        'Model': e['model_name'],\n"
            "        'Öznitelik Alt Kümesi (Sayı)': f\"{e['fs_label']} ({e['n_features']})\",\n"
            "        'ÇD RMSE (€)': rmse_s,\n"
            "        'Eğitim RMSE (€)': f\"{e['train_rmse_mean']:,.1f}\",\n"
            "        'ÇD MAE (€)': mae_s,\n"
            "        'ÇD R²': r2_s,\n"
            "        'ÇD MAPE (%)': mape_s,\n"
            "        'Nihai Test Skoru': test_s,\n"
            "        'Eğitim Süresi (sn)': e['fit_time_s'],\n"
            "    })\n"
            "comp_df = pd.DataFrame(rows)\n"
            "pd.set_option('display.max_columns', None)\n"
            "pd.set_option('display.width', 180)\n"
            "comp_df"
        ),
        nbf.v4.new_code_cell(
            "display(Image(filename='figures/fig4_model_comparison.png', width=920))"
        ),
        nbf.v4.new_markdown_cell(
            "**Karşılaştırma Tablosu Yorumu (Ölçüt §6):** "
            "Kukla ortalama modeline kıyasla tüm temel ve topluluk modelleri büyük kazanç sağlamış; seçilen en iyi topluluk modeli test kümesinde RMSE'yi %50'nin üzerinde ve MAE'yi yaklaşık %60 azaltmıştır. "
            "Öznitelik seçimi açısından Filtre (ANOVA F) ve Gömülü (L1/Lasso) yolları öznitelik sayısını ~93'ten 25–30'a indirerek eğitim süresini belirgin hızlandırmış ve performansı büyük ölçüde korumuş; buna karşın PCA (%95 varyans) kritik `overall` sinyalini sulandırdığı için performansı düşürmüştür. "
            "Eğitim ve ÇD RMSE karşılaştırması, derin Rastgele Orman / Ekstra Ağaçlar modellerinde belirgin eğitim–ÇD aşırı öğrenme farkı oluştuğunu, buna karşın düzenlileştirilmiş Gradyan Artırma (HistGradientBoosting) ve Log-Ridge modellerinin daha dar genelleme farkıyla daha dengeli öğrendiğini göstermektedir. "
            "Ayrıca `Log-Ridge` yapılandırması mutlak yüzde hatada (MAPE) çarpımsal ölçek sayesinde en düşük görece hatayı üretirken, büyük maaş hatalarını cezalandıran birincil ölçüt RMSE'de topluluk modelleri açık üstünlük kurmuştur."
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Hata Analizi, Permütasyon Önemi ve Etik/Adalet Alt Grup Kontrolü (Ölçüt §7)\n"
            "Seçilen nihai modelin test kümesindeki artık grafiği, maaş dilimi/yaş/uyruk kırılımlarındaki hata profili ve en etkili öznitelikleri aşağıda incelenmektedir."
        ),
        nbf.v4.new_code_cell(
            "display(Image(filename='figures/fig5_error_analysis.png', width=920))\n"
            "display(Image(filename='figures/fig6_feature_importance.png', width=760))"
        ),
        nbf.v4.new_code_cell(
            "print('--- Maaş Dilimine Göre Test Hata Profili ---')\n"
            "display(pd.DataFrame(res['error_analysis']['wage_tiers']).T)\n"
            "print('--- Uyruk Gruplarına Göre Adalet / Hata Profili ---')\n"
            "display(pd.DataFrame(res['error_analysis']['nationality_groups']).T)\n"
            "print('--- Yaş Gruplarına Göre Hata Profili ---')\n"
            "display(pd.DataFrame(res['error_analysis']['age_groups']).T)"
        ),
        nbf.v4.new_markdown_cell(
            "**Hata ve Yorumlama Özeti:** Artık grafiği güçlü heteroskedastisite göstermektedir: düşük ve orta maaş dilimlerinde hata çok düşükken >50K € elit dilimde kulüp/lig bütçesi bilgisinin yokluğu nedeniyle sistematik eksik tahmin oluşmaktadır. "
            "Permütasyon önemi `overall` puanının açık ara birinci, `nationality_name` özniteliğinin ise yerel lig bütçelerinin vekili (proxy) olarak ikinci belirleyici olduğunu göstermekte; bu bulgu uyruk bazlı adalet izlemesinin önemini ortaya koymaktadır."
        ),
    ]
    nb["cells"] = cells
    out = REPO_ROOT / "YunusEmreSen_2040301022_Yunus_FET445_2.ipynb"
    with open(out, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Created {out.name}")


if __name__ == "__main__":
    build_notebook_1()
    build_notebook_2()
