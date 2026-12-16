# BYM303 – AI Algoritmalarında Zaman, Bellek, Enerji ve Performans Analizi

Beş klasik makine öğrenmesi modelinin (LR, KNN, SVM, DT, RF) eğitim ve tahmin aşamalarında harcadığı **süre, bellek ve enerjiyi**, sınıflandırma başarısıyla birlikte, farklı eğitim verisi boyutlarında karşılaştıran bir deney çalışması.

*A benchmark of five scikit-learn classifiers on the Adult dataset, measuring training/inference time, peak memory and CPU energy (CodeCarbon, RAPL) alongside accuracy, F1 and ROC-AUC.*

Konu: **Machine Learning** · Veri: **Adult (OpenML id=1590)** · Modeller: LR, KNN, SVM, DT, RF

BYM303 Algoritma Analizi, İstanbul Sağlık ve Teknoloji Üniversitesi, 2026–2027 Güz.

## Durum

- [x] Ortak ölçüm altyapısı (`measure.py`)
- [x] Deney betiği ve model ayarları (`run_experiments.py`)
- [x] 5 modelin tam koşum sonuçları: 4 veri oranı × 5 tekrar (`results/`)
- [x] Sonuçların analizi, tablolar ve grafikler (`analyze.py`, `analysis_output/`)
- [x] Rapor (IEEE konferans formatı): `rapor/BYM303_Rapor.pdf`

## Kurulum

Sonuçlar Python 3.12 ile alındı (`results/setup.json`).

```bash
pip install -r requirements.txt
```

İlk çalıştırmada Adult veri seti OpenML'den indirilip `data/adult.csv` olarak kaydedilir. `data/` klasörü repoya eklenmez.

## Dosyalar

| Dosya / klasör | Ne yapar |
|---|---|
| `measure.py` | Ortak ölçüm altyapısı (veri, ön işleme, süre/bellek/enerji ölçümü) |
| `run_experiments.py` | Modeller ve deney çalıştırma. Hiperparametreler sadece `MODELS` sözlüğünde |
| `results/results_<MODEL>.csv` | Her satır: model × veri oranı × tekrar |
| `results/setup.json` | Veri seti bilgisi + donanım/kütüphane sürümleri |
| `analyze.py` | İstatistikler (ortalama ± std, %95 GA), ölçeklenme üsleri, tablolar ve grafikler |
| `analysis_output/` | `analyze.py` çıktıları: `tables/` ve `figures/` |
| `rapor/` | Rapor: `BYM303_Rapor.pdf` ve LaTeX kaynağı (XeLaTeX ile derlenir) |

## Kullanım

```bash
python run_experiments.py --quick --models LR KNN   # hızlı deneme (~1-2 dk)
python run_experiments.py                           # tam koşum: tüm modeller (tek bilgisayarda)
python run_experiments.py --synthetic --quick       # internet yoksa sentetik veriyle test
python analyze.py                                   # results/ -> analysis_output/
```

## Ölçüm yöntemi

- **Veri:** %80/%20 stratified train/test, seed=42. Test seti sabit; eğitim seti %10, %25, %50, %100 oranlarında alt-örneklenir.
- **Ön işleme:** Sayısal özelliklere StandardScaler, kategoriklere One-Hot (104 özellik); sadece eğitim setine fit edilir.
- **Tekrar:** Her oran için 5 tekrar (seed 42–46) → ortalama ± std ve t dağılımına dayalı %95 güven aralığı.
- **Süre:** `time.perf_counter`. Önce 1 ısınma/pilot koşumu yapılır.
- **Enerji:** CodeCarbon 3.3.3 `OfflineEmissionsTracker` ("machine" modu). Windows 11'de CPU enerjisi Energy Meter Interface üzerinden **RAPL sayaçlarından ölçülür** (`codecarbon.core.windows_emi.is_emi_available()` → `True`). Kısa işlemler ~10 s'lik toplu pencerede tekrarlanır, toplam süre ve enerji tekrar sayısına bölünür (Akpınar et al., 2026 ile aynı yaklaşım). **Ana metrik `cpu_energy_J`**; `energy_J` GPU ve RAM tahminini de içerir.
- **Bellek:** Her fit/predict için temiz bir alt süreçte tepe bellek artışı (psutil + işletim sisteminin peak sayacı). Böylece C/C++ tarafındaki tahsisler (libsvm, ağaç yapıları) da ölçülür ve süre/enerji ölçümü etkilenmez.
- **Adillik:** Tüm hesaplama tek iş parçacığına sabitlenir (model `n_jobs=1` + NumPy/BLAS/OpenMP `=1`), aynı bölmeler, aynı donanım.

## Ekip

| Öğrenci No | Ad Soyad |
|---|---|
| 240601020 | Muhammet Azat Anşin |
| 240601026 | Alperen Sezer |
| 240601028 | Salih Gökdere |
| 240601059 | Halil Nebi Kösebey |
| 240601062 | Onur Berat Gürkan |
