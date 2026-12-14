# BYM303 – AI Algoritmalarında Zaman, Bellek, Enerji ve Performans Analizi

Konu: **Machine Learning** · Veri: **Adult (OpenML id=1590)** · Modeller: LR, KNN, SVM, DT, RF

## Kurulum
```bash
pip install -r requirements.txt
```
İlk çalıştırmada Adult veri seti OpenML'den indirilip `data/adult.csv` olarak kaydedilir.

## Dosyalar
| Dosya | Ne yapar |
|---|---|
| `measure.py` | Ortak ölçüm altyapısı (veri, ön işleme, süre/bellek/enerji ölçümü). **Kimse değiştirmez**, değişiklik gerekiyorsa Azat'a söylenir. |
| `run_experiments.py` | Modeller ve deney çalıştırma. Hiperparametreler sadece `MODELS` sözlüğünde. |
| `results/results_<MODEL>.csv` | Her satır: model × veri oranı × tekrar |
| `results/setup.json` | Veri seti bilgisi + donanım/kütüphane sürümleri (rapordaki Deney Ortamı tablosu) |

## Kullanım
```bash
python run_experiments.py --quick --models LR KNN   # kendi modelini dene (~1-2 dk)
python run_experiments.py --models SVM DT           # kendi modellerinin tam koşumu
python run_experiments.py                           # FİNAL: tüm modeller (tek bilgisayarda!)
```

## Ölçüm yöntemi (rapora girecek)
- **Veri:** %80/%20 stratified train/test, seed=42. Test seti sabit; eğitim seti %10, %25, %50, %100 oranlarında alt-örneklenir.
- **Ön işleme:** Sayısal özelliklere StandardScaler, kategoriklere One-Hot; sadece eğitim setine fit edilir.
- **Tekrar:** Her oran için 5 tekrar (seed 42–46) → mean ± std.
- **Süre:** `time.perf_counter`. Önce 1 ısınma/pilot koşumu yapılır.
- **Enerji:** CodeCarbon `OfflineEmissionsTracker` (Türkiye). Kısa işlemler ~10 s'lik toplu pencerede tekrarlanır, toplam süre ve enerji tekrar sayısına bölünür (Akpınar et al., 2026 ile aynı yaklaşım). **Ana metrik `cpu_energy_J`**; `energy_J` GPU/RAM tahminini de içerir.
- **Bellek:** Her fit/predict için temiz bir alt süreçte peak bellek artışı (psutil + işletim sisteminin peak sayacı). Böylece C/C++ tarafındaki tahsisler (libsvm, ağaç yapıları) da ölçülür ve süre/enerji ölçümü etkilenmez.
- **Adillik:** Tüm hesaplama tek iş parçacığına sabitlenir (model `n_jobs=1` + NumPy/BLAS/OpenMP `=1`), aynı bölmeler, aynı donanım.

## Final koşum öncesi kontrol
- Laptop şarja takılı, güç modu "Dengeli", diğer programlar kapalı.
- `results/` klasörü boş (eski deneme sonuçları silinmiş).
- Tahmini süre: tüm modeller için ~1,5–2 saat (en uzun SVM).
- Windows'ta Intel RAPL'a erişim olmadığı için CodeCarbon enerjiyi CPU yüküne göre **tahmin eder**. Bu, raporun Limitations kısmında belirtilmeli.
