# Bank Kredit Kartı Portfelində Risk Analitikası və Defolt Proqnozu

Bu layihə **satış datası olmayan**, real bank sektoruna aid məlumat bazası (**UCI Machine Learning Repository — Default of Credit Card Clients #350**, 30,000 müştəri) üzərində qurulmuş end-to-end magistr səviyyəli data analitika layihəsidir.

## Birbaşa Keçidlər (Əmr Yazmadan Açılan Fayllar)
- **İnteraktiv Dashboard:** [`dashboard.html`](dashboard.html) — Heç bir server və ya terminal əmri tələb etmir; birbaşa brauzerdə açaraq Kredit Limiti, Təhsil, Yaş və Cins filtrlərini, 2D PCA anomaliya xəritəsini, hipotez testlərini və defolt risk proqnozlarını interaktiv araşdıra bilərsiniz.
- **15 Slaydlıq Təqdimat:** [`presentation.pptx`](presentation.pptx) — 1-ci slayd *Data ilə Tanışlıq*, 2-ci slayd *Data Pipeline Arxitekturası və skriptlərin izahı*, qalan slaydlar isə dashboard qrafikləri və məruzəçi danışıq qeydləri ilə tam müdafiə təqdimatıdır.

## Python Skriptləri (Hər Sətir Azərbaycan Dilində Şərh Olunmuşdur)
1. `scripts/01_data_cleaning.py` — 35 dublikat müştəri profilinin silinməsi, sənədsiz `EDUCATION` (`0, 5, 6`) və `MARRIAGE` (`0`) kodlarının təmizlənməsi, sütun adlarının standartlaşdırılması və `Utilization_Ratio`, `Payment_to_Bill_Ratio`, `Max_Delay_Months` kimi bank göstəricilərinin yaradılması.
2. `scripts/02_anomaly_detection.py` — `Modified Z-Score`, `IQR Struktur`, `Isolation Forest` və `Local Outlier Factor` metodlarının konsensusu ilə 1,847 anomal bank hesabının (6.16%) aşkarlanması və 2D PCA proyeksiyası.
3. `scripts/03_hypothesis_testing.py` — `Shapiro-Wilk` / `D'Agostino-Pearson` normallıq yoxlaması, `Mann-Whitney U`, `Welch t-test`, `Kruskal-Wallis H`, `Spearman` korrelyasiyası və `Ki-kvadrat` testləri (`Benjamini-Hochberg FDR α=0.05` düzəlişi və effekt ölçüləri ilə).
4. `scripts/04_forecasting.py` — 80/20 stratifikasiyalı bölgü və 5-qatlı `StratifiedKFold` CV ilə `Prior Baseline`, `Logistic Regression`, `Random Forest` və `HistGradientBoosting` (`ROC-AUC = 0.7794`) modellərinin müqayisəsi və Aşağı/Orta/Yüksək Risk pillələrinin kalibrasiyası.
5. `scripts/05_generate_dashboard.py` — Real bank datası və nəticələri birbaşa tək `dashboard.html` faylına yığan generator.

## Əsas Nəticələr
- **Data Təmizliyi:** `30,000 × 25` xam bank datasından `29,965 × 39` təmiz, 0% itkili kredit portfeli hazırlandı.
- **Anomaliyalar:** 1,847 konsensus anomal hesab (445 kritik 3+ metod hesabı) aşkarlandı.
- **Hipotez Testləri:** Bütün 6 sıfır hipotezi rədd edildi; son ayda gecikməsi olanlarda defolt nisbəti **50.38%**, gecikməsi olmayanlarda isə **13.84%** təşkil etdi ($V=0.369$).
- **Defolt Proqnozu:** `HistGradientBoosting` modelinin Yüksək Risk (`>50%`) qrupuna saldığı müştərilərdə faktiki defolt **67.08%** (portfel ortalamasından 3 dəfə yüksək) oldu.
