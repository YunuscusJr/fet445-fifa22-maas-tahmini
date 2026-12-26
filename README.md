# FIFA 22 Oyuncu Maaş Tahmini — Veri Madenciliği (FET445) Final Projesi

Bu depo, **Veri Madenciliği (FET445)** dersi final projesi kapsamında **FIFA 22 Oyuncu Verisi (OpenML-CTR23, ID: 45012)** üzerinde haftalık profesyonel futbolcu maaşlarının (`wage_eur`) **Regresyon** rotasında tahmin edilmesi çalışmasının tüm yeniden üretilebilir kodlarını, veri sözlüğünü, ortak katmanlı veri bölmelerini, çalıştırılmış Jupyter not defterlerini, görsellerini ve raporlarını içerir.

- **Öğrenci:** Yunus Emre Şen (Öğrenci No: `2040301022`, E-posta: `yunusemresen@stu.topkapi.edu.tr`)
- **Ekip / Grup Adı:** `Yunus` (Bireysel Proje)
- **GitHub Deposu:** https://github.com/YunuscusJr/fet445-fifa22-maas-tahmini
- **Sunum Videosu (YouTube):** *[≤10 dakikalık liste dışı / herkese açık YouTube bağlantısı eklenecektir]*

---

## Araştırma Sorusu
*FIFA 22 oyun içi teknik, fiziksel ve demografik oyuncu nitelikleri kullanılarak profesyonel futbolcuların haftalık maaşları (`wage_eur`) doğrusal, uzaklık tabanlı, ağaç tabanlı ve topluluk regresyon yöntemleriyle ne kadar doğru öngörülebilir?*

## Veri Seti ve Atıf (IEEE)
- **Veri Seti:** `fifa` (OpenML-CTR23 kıyaslama paketi, ID: `45012`) — 19.178 profesyonel futbolcu, 29 sütun (28 girdi özniteliği + 1 hedef `wage_eur`; 0 eksik değer, PII ve hedef sızıntısı sütunları önceden ayıklanmış).
- **Lisans:** `CC0: Public Domain`
- **Veri Sözlüğü:** Tüm 29 sütun, dışarıda bırakılan kimlik/sızıntı sütunları ve türetilen 9 öznitelik [data/data_dictionary.md](data/data_dictionary.md) dosyasında belgelenmiştir.
- **Atıf:** OpenML, "fifa (Dataset ID: 45012)," OpenML-CTR23 Repository, 2023. [Çevrimiçi]. Erişim: https://www.openml.org/search?type=data&status=active&id=45012 (Orijinal derleme: S. Leone, Kaggle *FIFA 22 Complete Player Dataset*, 2021).

---

## Kurulum ve Çalıştırma Sırası (Yeniden Üretilebilirlik)

Tüm dosya yolları depo kök dizinine göre **görelidir** ve tüm rastgele işlemler `RANDOM_STATE = 42` sabit tohumu ile kilitlenmiştir.

### 1. Ortam Kurulumu
```bash
git clone https://github.com/YunuscusJr/fet445-fifa22-maas-tahmini.git
cd fet445-fifa22-maas-tahmini
python3 -m venv .venv
source .venv/bin/activate      # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Veriyi Edinme (İsteğe Bağlı — CSV Depoda Hazırdır)
```bash
python data/download_data.py
```

### 3. Deneyleri ve Grafikleri Yeniden Üretme
Ortak katmanlı %80/%20 eğitim-test bölmesini (`data/splits/`), 4 öznitelik seçimi yolunu (`Tüm Öznitelikler`, `Filtre: ANOVA F`, `Gömülü: L1/Lasso`, `PCA`), **Kukla → Temel → Topluluk** (3 topluluk modeli dahil) 5-katlı ÇD karşılaştırmasını, tek seferlik nihai test değerlendirmesini ve 300 DPI grafikleri yeniden üretmek için:
```bash
python src/run_experiments.py
```

### 4. Numaralı Not Defterlerini Sırayla Çalıştırma
Not defterleri aşağıdaki sırayla baştan sona hatasız çalışır:
1. **`YunusEmreSen_2040301022_Yunus_FET445_1.ipynb`** — Veri tanıtımı, tam veri sözlüğü, keşifsel veri analizi (EDA) görselleştirmeleri, çoklu doğrusallık incelemesi, ortak katmanlı veri bölmesinin oluşturulması/doğrulanması ve kukla model kontrolü.
2. **`YunusEmreSen_2040301022_Yunus_FET445_2.ipynb`** — Sızıntısız `Pipeline` içi öznitelik mühendisliği ve öznitelik seçimi yolları, Kukla → Temel → Topluluk model karşılaştırma tablosu (RMSE, MAE, R², MAPE, Eğitim–ÇD aşırı öğrenme farkı, eğitim süresi), tek seferlik test değerlendirmesi, hata/artık analizi, permütasyon önemi ve uyruk/yaş adalet analizi.

### 5. Final Raporunu Yeniden Derleme (İsteğe Bağlı)
```bash
python report/build_report.py
```

---

## Depo Yapısı
```text
fet445-fifa22-maas-tahmini/
├── README.md
├── requirements.txt
├── YunusEmreSen_2040301022_Yunus_FET445_ProjectOutline.pdf   # 10. hafta Proje Önerisi (PDF)
├── YunusEmreSen_2040301022_Yunus_FET445_ProjectReport.pdf    # Final Raporu (PDF)
├── YunusEmreSen_2040301022_Yunus_FET445_1.ipynb              # Notebook 1: Veri Tanıtımı, EDA & Ortak Bölme
├── YunusEmreSen_2040301022_Yunus_FET445_2.ipynb              # Notebook 2: Modelleme, Karşılaştırma & Hata Analizi
├── data/
│   ├── download_data.py                                      # OpenML ID 45012 indirme betiği
│   ├── fifa_openml_45012.csv                                 # Ham tablo verisi (19.178 × 29)
│   ├── data_dictionary.md                                    # Tam veri sözlüğü (6 sütun + çıkarılan sütunlar)
│   └── splits/                                               # Saklanan katmanlı eğitim/test & 5-katlı ÇD indeksleri
│       ├── split_indices.json
│       ├── train_indices.csv
│       └── test_indices.csv
├── src/
│   ├── preprocessing.py                                      # Ortak FifaFeatureEngineer ve sızıntısız Pipeline üreticileri
│   └── run_experiments.py                                    # Uçtan uca deney ve grafik betiği
├── results/
│   ├── results_summary.json                                  # Tüm ÇD, eğitim, test, hata ve önem çıktıları
│   └── model_comparison_table.csv                            # Zorunlu model karşılaştırma tablosu
├── figures/                                                  # 300 DPI Türkçe rapor ve EDA grafikleri
└── report/
    ├── build_report.py                                       # Word şablonundan final raporu üreticisi
    └── YunusEmreSen_2040301022_Yunus_FET445_ProjectReport.docx
```

*(Not: Sunum kaydı tamamlandığında `YunusEmreSen_2040301022_Yunus_FET445_Presentation.mp4` (<100 MB) dosyası bu kök dizine eklenip YouTube bağlantısı rapor kapak sayfasına ve bu README dosyasına işlenecektir.)*
