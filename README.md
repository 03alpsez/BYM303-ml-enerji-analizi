# BYM303 – AI Algoritmalarında Zaman, Bellek, Enerji ve Performans Analizi

> 🚧 **Durum: devam ediyor.** Ölçüm altyapısı ve 5 modelin deney sonuçları yüklendi; analiz ve rapor henüz repoda yok.

Beş klasik makine öğrenmesi modelinin (LR, KNN, SVM, DT, RF) eğitim ve tahmin aşamalarında harcadığı **süre, bellek ve enerjiyi**, sınıflandırma başarısıyla birlikte, farklı eğitim verisi boyutlarında karşılaştıran bir deney çalışması.

*A benchmark of five scikit-learn classifiers on the Adult dataset, measuring training/inference time, peak memory and CPU energy (CodeCarbon) alongside accuracy, F1 and ROC-AUC.*

Konu: **Machine Learning** · Veri: **Adult (OpenML id=1590)** · Modeller: LR, KNN, SVM, DT, RF

## Şu ana kadar yapılanlar

- [x] Ortak ölçüm altyapısı (`measure.py`)
- [x] Deney betiği ve model ayarları (`run_experiments.py`)
- [x] 5 modelin tam koşum sonuçları: 4 veri oranı × 5 tekrar (`results/`)
- [ ] Sonuçların analizi ve grafikler
- [ ] Rapor

## Kurulum

Sonuçlar Python 3.12 ile alındı (`results/setup.json`).

```bash
pip install -r requirements.txt
```

İlk çalıştırmada Adult veri seti OpenML'den indirilip `data/adult.csv` olarak kaydedilir. `data/` klasörü repoya eklenmez.

## Dosyalar

| Dosya | Ne yapar |
|---|---|
| `measure.py` | Ortak ölçüm altyapısı (veri, ön işleme, süre/bellek/enerji ölçümü) |
| `run_experiments.py` | Modeller ve deney çalıştırma. Hiperparametreler sadece `MODELS` sözlüğünde |
| `results/results_<MODEL>.csv` | Her satır: model × veri oranı × tekrar |
| `results/setup.json` | Veri seti bilgisi + donanım/kütüphane sürümleri (rapordaki Deney Ortamı tablosu) |

## Kullanım

```bash
python run_experiments.py --quick --models LR KNN   # kendi modelini dene (~1-2 dk)
python run_experiments.py --models SVM DT           # kendi modellerinin tam koşumu
python run_experiments.py                           # FİNAL: tüm modeller (tek bilgisayarda!)
python run_experiments.py --synthetic --quick       # internet yoksa sentetik veriyle test
```

## Ölçüm yöntemi

- **Veri:** %80/%20 stratified train/test, seed=42. Test seti sabit; eğitim seti %10, %25, %50, %100 oranlarında alt-örneklenir.
- **Ön işleme:** Sayısal özelliklere StandardScaler, kategoriklere One-Hot; sadece eğitim setine fit edilir.
- **Tekrar:** Her oran için 5 tekrar (seed 42–46) → mean ± std.
- **Süre:** `time.perf_counter`. Önce 1 ısınma/pilot koşumu yapılır.
- **Enerji:** CodeCarbon `OfflineEmissionsTracker` (Türkiye). Kısa işlemler ~10 s'lik toplu pencerede tekrarlanır, toplam süre ve enerji tekrar sayısına bölünür (Akpınar et al., 2026 ile aynı yaklaşım). **Ana metrik `cpu_energy_J`**; `energy_J` GPU/RAM tahminini de içerir.
- **Bellek:** Her fit/predict için temiz bir alt süreçte peak bellek artışı (psutil + işletim sisteminin peak sayacı). Böylece C/C++ tarafındaki tahsisler (libsvm, ağaç yapıları) da ölçülür ve süre/enerji ölçümü etkilenmez.
- **Adillik:** Tüm hesaplama tek iş parçacığına sabitlenir (model `n_jobs=1` + NumPy/BLAS/OpenMP `=1`), aynı bölmeler, aynı donanım.
- **Sınırlama:** Windows'ta Intel RAPL'a erişim olmadığı için CodeCarbon enerjiyi CPU yüküne göre **tahmin eder**. Bu, raporun Limitations kısmında belirtilmeli.

## Ekip için notlar

- `measure.py` dosyasını kimse değiştirmez; değişiklik gerekiyorsa Azat'a söylenir.
- Hiperparametreler yalnızca `run_experiments.py` içindeki `MODELS` sözlüğünden değiştirilir.

**Final koşum öncesi kontrol:**
- Laptop şarja takılı, güç modu "Dengeli", diğer programlar kapalı.
- `results/` klasörü boş (eski deneme sonuçları silinmiş).
- Tahmini süre: tüm modeller için ~1,5–2 saat (en uzun SVM).
