# Veri Sözlüğü — FIFA 22 Oyuncu Verisi (OpenML-CTR23, ID: 45012)

Bu veri sözlüğü, **FET445 Final Projesi Değerlendirme Ölçütleri (Bölüm 1)** gereğince her değişkenin adını, açıklamasını, türünü, birim/kategorilerini, eksik değer yüzdesini ve modellemedeki rolünü belgeler.

- **Kaynak:** OpenML-CTR23 kıyaslama paketi `fifa` (ID: 45012); orijinal derleme: Stefano Leone (2021), Kaggle *FIFA 22 Complete Player Dataset* (`players_22.csv`, SoFIFA kayıtları).
- **Lisans:** CC0: Public Domain.
- **Bir satırın temsil ettiği birim:** 2022 sezonunda FIFA 22 kariyer modunda yer alan tek bir erkek profesyonel futbolcu.
- **Boyut:** 19.178 satır × 29 sütun (1 hedef + 28 girdi özniteliği; eksik değer: %0).

## 1. Veri Setindeki Değişkenler (29 Sütun)

| # | Ad | Açıklama | Tür | Birim / Kategoriler | Eksik (%) | Rol |
|---:|---|---|---|---|---:|---|
| 1 | `wage_eur` | Oyuncunun haftalık brüt maaşı | Sayısal (sürekli) | EUR/hafta (500 – 350.000; medyan 3.000) | %0,0 | **Hedef** |
| 2 | `age` | Oyuncunun yaşı | Sayısal (sayım) | Yıl (16 – 54) | %0,0 | Öznitelik |
| 3 | `height_cm` | Oyuncunun boy uzunluğu | Sayısal (sürekli) | cm (155 – 206) | %0,0 | Öznitelik |
| 4 | `weight_kg` | Oyuncunun vücut ağırlığı | Sayısal (sürekli) | kg (49 – 110) | %0,0 | Öznitelik |
| 5 | `nationality_name` | Oyuncunun uyruğu | Kategorik (nominal) | 163 ülke (en sık: England, Germany, Spain, France, Argentina) | %0,0 | Öznitelik (hassas) |
| 6 | `overall` | Mevcut genel FIFA yetenek değerlendirmesi | Sayısal (sıralı/puan) | 0–99 puan (47 – 93) | %0,0 | Öznitelik |
| 7 | `potential` | Gelecekteki potansiyel FIFA yetenek değerlendirmesi | Sayısal (sıralı/puan) | 0–99 puan (49 – 95) | %0,0 | Öznitelik |
| 8 | `attacking_crossing` | Orta açma becerisi | Sayısal (puan) | 0–99 puan (6 – 94) | %0,0 | Öznitelik |
| 9 | `attacking_finishing` | Bitiricilik becerisi | Sayısal (puan) | 0–99 puan (2 – 95) | %0,0 | Öznitelik |
| 10 | `attacking_heading_accuracy` | Kafa vuruşu isabeti | Sayısal (puan) | 0–99 puan (5 – 93) | %0,0 | Öznitelik |
| 11 | `attacking_short_passing` | Kısa pas isabeti | Sayısal (puan) | 0–99 puan (7 – 94) | %0,0 | Öznitelik |
| 12 | `attacking_volleys` | Vole vuruş becerisi | Sayısal (puan) | 0–99 puan (3 – 90) | %0,0 | Öznitelik |
| 13 | `skill_dribbling` | Top sürme (dripling) becerisi | Sayısal (puan) | 0–99 puan (4 – 96) | %0,0 | Öznitelik |
| 14 | `skill_curve` | Falso verme becerisi | Sayısal (puan) | 0–99 puan (6 – 94) | %0,0 | Öznitelik |
| 15 | `skill_fk_accuracy` | Serbest vuruş isabeti | Sayısal (puan) | 0–99 puan (4 – 94) | %0,0 | Öznitelik |
| 16 | `skill_long_passing` | Uzun pas isabeti | Sayısal (puan) | 0–99 puan (9 – 93) | %0,0 | Öznitelik |
| 17 | `skill_ball_control` | Top kontrolü becerisi | Sayısal (puan) | 0–99 puan (8 – 96) | %0,0 | Öznitelik |
| 18 | `movement_acceleration` | Hızlanma yeteneği | Sayısal (puan) | 0–99 puan (14 – 97) | %0,0 | Öznitelik |
| 19 | `movement_sprint_speed` | Maksimum koşu hızı | Sayısal (puan) | 0–99 puan (15 – 97) | %0,0 | Öznitelik |
| 20 | `movement_agility` | Çeviklik | Sayısal (puan) | 0–99 puan (18 – 96) | %0,0 | Öznitelik |
| 21 | `movement_reactions` | Oyun içi reaksiyon hızı | Sayısal (puan) | 0–99 puan (25 – 94) | %0,0 | Öznitelik |
| 22 | `movement_balance` | Denge puanı | Sayısal (puan) | 0–99 puan (15 – 96) | %0,0 | Öznitelik |
| 23 | `defending_standing_tackle` | Ayakta top kapma becerisi | Sayısal (puan) | 0–99 puan (5 – 93) | %0,0 | Öznitelik |
| 24 | `defending_sliding_tackle` | Kayarak top kapma becerisi | Sayısal (puan) | 0–99 puan (5 – 92) | %0,0 | Öznitelik |
| 25 | `goalkeeping_diving` | Kaleci atlayışı | Sayısal (puan) | 0–99 puan (2 – 91) | %0,0 | Öznitelik |
| 26 | `goalkeeping_handling` | Kaleci top tutuşu | Sayısal (puan) | 0–99 puan (2 – 92) | %0,0 | Öznitelik |
| 27 | `goalkeeping_kicking` | Kaleci degaj/vuruşu | Sayısal (puan) | 0–99 puan (2 – 93) | %0,0 | Öznitelik |
| 28 | `goalkeeping_positioning` | Kaleci pozisyon alma | Sayısal (puan) | 0–99 puan (2 – 92) | %0,0 | Öznitelik |
| 29 | `goalkeeping_reflexes` | Kaleci refleksleri | Sayısal (puan) | 0–99 puan (2 – 90) | %0,0 | Öznitelik |

## 2. Dışarıda Bırakılan Orijinal Sütunlar (Kimlik & Hedef Sızıntısı)

OpenML-CTR23 sürümü (`ID: 45012`), ham Kaggle `players_22.csv` dosyasından aşağıdaki değişken gruplarını **önceden dışarıda bırakarak** kimlik bilgisini ve hedef sızıntısını önlemiştir:

| Değişken Grubu | Tür | Rol | Dışarıda Bırakılma Gerekçesi |
|---|---|---|---|
| `sofifa_id`, `short_name`, `long_name`, `player_url`, `player_face_url` | Kimlik / Metin | Dışarıda bırakılan (kimlik) | Kişisel tanımlayıcı (PII) ve benzersiz kimlik sütunları; genelleme değeri yoktur. |
| `value_eur`, `release_clause_eur` | Sayısal (EUR) | Dışarıda bırakılan (**hedef sızıntısı**) | Oyuncunun sözleşme/piyasa değeri haftalık maaşla eşzamanlı ve doğrudan türetilmiş olduğundan hedef değişkeni sızdırır. |
| `club_name`, `club_contract_valid_until`, `club_joined` | Kategorik / Tarih | Dışarıda bırakılan | Sözleşme sonrası kulüp bütçesi bilgisini taşıdığından beceri temelli maaş modellemesinin dışında tutulmuştur. |

## 3. Pipeline İçinde Türetilen Öznitelikler (Öznitelik Mühendisliği)

Tüm türetmeler hedeften bağımsız (`stateless`) olup `src/preprocessing.py` içindeki `FifaFeatureEngineer` dönüştürücüsü tarafından her çapraz doğrulama katmanında uygulanır:

| Türetilen Ad | Formül / Tanım | Tür | Gerekçe |
|---|---|---|---|
| `potential_gap` | `potential - overall` | Sayısal | Genç oyuncuların gelişim potansiyeli primini yakalar. |
| `bmi` | `weight_kg / (height_cm / 100)^2` | Sayısal | Boy ve kilo bilgisini tek bir fiziksel yapı oranında birleştirir. |
| `attacking_mean` | 5 `attacking_*` sütununun ortalaması | Sayısal | Hücum profili özeti (çoklu doğrusallığı özetler). |
| `skill_mean` | 5 `skill_*` sütununun ortalaması | Sayısal | Teknik beceri özeti. |
| `movement_mean` | 5 `movement_*` sütununun ortalaması | Sayısal | Atletik/hareket profili özeti. |
| `defending_mean` | 2 `defending_*` sütununun ortalaması | Sayısal | Savunma profili özeti. |
| `gk_mean` | 5 `goalkeeping_*` sütununun ortalaması | Sayısal | Kalecilik profili özeti. |
| `is_gk_profile` | `1` eğer `gk_mean > 45`, değilse `0` | İkili | Kaleci ve saha oyuncusu rejim ayrımını açıkça kodlar. |
| `overall_sq` | `overall^2` | Sayısal | Doğrusal modellerin `overall`–`wage_eur` arasındaki üstel artışı yakalamasını sağlar. |
