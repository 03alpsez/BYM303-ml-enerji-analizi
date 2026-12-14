"""
BYM303 Algoritma Analizi - Ortak ölçüm altyapısı
=================================================
Herkes BU dosyayı kullanır; kendi ölçüm kodunu yazmaz.

Ölçülenler (her model, her veri boyutu, her tekrar için):
  - fit / predict süresi (s)          -> time.perf_counter
  - fit / predict enerjisi (kWh, J)   -> CodeCarbon (OfflineEmissionsTracker, TUR)
  - fit / predict peak bellek (MB)    -> her ölçüm TEMİZ bir alt süreçte (psutil + OS peak sayacı),
        C/C++ tahsisleri (libsvm, ağaç yapıları) dahil; süre/enerji ölçümünden ayrı
  - Accuracy, Precision, Recall, F1, ROC-AUC
  - Model boyutu (MB, pickle)

Enerji ana metriği: cpu_energy_J (Akpınar et al., 2026 ile aynı). energy_J toplamı
GPU/RAM tahminini de içerir; laptopta boşta duran GPU bunu şişirebilir.

Kısa süren işlemler (ör. LR predict = birkaç ms) için enerji tek koşumda ölçülemez.
Bu yüzden Akpınar et al. (2026) makalesindeki gibi "toplu ölçüm penceresi" kullanılır:
işlem ~TARGET_WINDOW saniye dolana kadar tekrarlanır, toplam süre/enerji tekrar sayısına bölünür.

Adil karşılaştırma için TÜM hesaplama tek iş parçacığına sabitlenir (NumPy/BLAS/OpenMP dahil).
"""
import os
# Bu satırlar numpy/sklearn import edilmeden ÖNCE çalışmalı -> tek çekirdek
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import gc
import pickle
import random
import threading
import sys
import time
import warnings

import numpy as np
import psutil
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
# Kütüphaneler yüklendikten SONRA da çalışma anında tek iş parçacığına sınırla (çift güvence)
_THREAD_LIMIT = threadpool_limits(limits=1)

warnings.filterwarnings("ignore")
import logging
logging.getLogger("codecarbon").setLevel(logging.ERROR)

# ---------------------------------------------------------------- AYARLAR
BASE_SEED = 42
TEST_SIZE = 0.20
FRACTIONS = [0.10, 0.25, 0.50, 1.00]   # eğitim verisinin kullanılan oranı
REPEATS = 5                             # föy: en az 5 tekrar
TARGET_WINDOW = 10.0                    # toplu ölçüm penceresi (s)
MAX_REPS = 1000                         # pencere başına üst sınır
COUNTRY = "TUR"                         # CodeCarbon karbon yoğunluğu için
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------- VERİ
def _load_adult_raw():
    """Adult (OpenML id=1590). İlk seferde indirir, sonra data/adult.csv'den okur."""
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, "adult.csv")
    if not os.path.exists(path):
        from sklearn.datasets import fetch_openml
        df = fetch_openml(data_id=1590, as_frame=True).frame
        df.to_csv(path, index=False)
    return pd.read_csv(path)


def _load_synthetic():
    """İnternet yoksa / hızlı test için: Adult benzeri sentetik veri."""
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=48842, n_features=14, n_informative=8,
                               weights=[0.76], random_state=BASE_SEED)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(14)])
    df["class"] = y
    return df


def load_data(synthetic=False):
    """
    Ön işlenmiş ve SABİT train/test bölmesini döndürür.
    Test seti her deneyde aynıdır; sadece eğitim seti alt-örneklenir.
    Döner: X_train, X_test, y_train, y_test (numpy) + bilgi sözlüğü
    """
    df = _load_synthetic() if synthetic else _load_adult_raw()
    target = "class"
    df = df.dropna().reset_index(drop=True)            # Adult'taki '?' satırları
    y = df[target].astype(str)
    y = (y == sorted(y.unique())[-1]).astype(int).values  # '>50K' -> 1
    X = df.drop(columns=[target])

    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=BASE_SEED)

    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])
    X_tr = pre.fit_transform(X_tr).astype(np.float32)   # sadece train'e fit -> sızıntı yok
    X_te = pre.transform(X_te).astype(np.float32)

    info = dict(n_samples=len(df), n_raw_features=X.shape[1],
                n_features_after_encoding=X_tr.shape[1],
                n_classes=2, positive_ratio=float(y.mean()),
                n_train=len(y_tr), n_test=len(y_te))
    return X_tr, X_te, y_tr, y_te, info


def subsample(X, y, frac, seed):
    """Eğitim setinden stratified alt örnek. frac=1.0 -> tamamı."""
    if frac >= 1.0:
        return X, y
    X_s, _, y_s, _ = train_test_split(X, y, train_size=frac, stratify=y, random_state=seed)
    return X_s, y_s


# ---------------------------------------------------------------- ÖLÇÜM
def _energy_window(fn, reps):
    """fn'i reps kez çalıştırır; toplam süre (s) ve enerji (kWh) döner."""
    from codecarbon import OfflineEmissionsTracker
    tracker = OfflineEmissionsTracker(country_iso_code=COUNTRY, measure_power_secs=1,
                                      save_to_file=False, log_level="error")
    gc.collect()
    tracker.start()
    t0 = time.perf_counter()
    out = None
    for _ in range(reps):
        out = fn()
    elapsed = time.perf_counter() - t0
    tracker.stop()
    d = tracker.final_emissions_data
    return elapsed, d.energy_consumed, d.cpu_energy, out


def _os_peak_bytes(proc):
    """İşletim sisteminin tuttuğu kesin süreç peak bellek sayacı (Windows: peak_wset, Linux: ru_maxrss)."""
    mi = proc.memory_info()
    if hasattr(mi, "peak_wset"):
        return mi.peak_wset
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024   # macOS: byte, Linux: KB


def _memory_child(phase, est, X, y, q):
    """
    TEMİZ bir alt süreçte tek bir fit/predict koşturur ve peak bellek artışını (MB) döndürür.
    Neden alt süreç: aynı süreçte önceki koşumlardan serbest kalan bellek yeniden kullanıldığı
    için RSS artmaz ve ölçüm ~0 çıkar; tracemalloc ise C/C++ tahsislerini (libsvm, ağaçlar) görmez.
    """
    gc.collect()
    proc = psutil.Process()
    base = proc.memory_info().rss
    os_peak0 = _os_peak_bytes(proc)
    peak = [base]
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            r = proc.memory_info().rss
            if r > peak[0]:
                peak[0] = r
            time.sleep(0.002)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    if phase == "fit":
        est.fit(X, y)
    else:
        est.predict(X)
    stop.set()
    th.join()
    os_peak1 = _os_peak_bytes(proc)
    top = max(peak[0], proc.memory_info().rss)
    if os_peak1 > os_peak0:          # kesin sayaç yeni bir tepe gördüyse onu kullan
        top = max(top, os_peak1)
    q.put(max(0.0, (top - base) / 1024 ** 2))


def peak_memory_mb(phase, est, X, y=None):
    """phase='fit' -> est (eğitilmemiş) X,y ile eğitilir; phase='predict' -> est (eğitilmiş) X'i tahmin eder."""
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_memory_child, args=(phase, est, X, y, q))
    p.start()
    import queue as _queue
    while True:
        try:
            val = q.get(timeout=2)
            break
        except _queue.Empty:
            if not p.is_alive():
                raise RuntimeError(f"Bellek ölçüm alt süreci çöktü (exit code {p.exitcode}).")
    p.join()
    return val


def measure(fn, batch=True):
    """
    Bir işlemin (fit veya predict) süresini ve enerjisini ölçer.
      1) pilot koşum -> tek koşum süresi
      2) toplu pencere: ~TARGET_WINDOW s dolacak kadar tekrar (batch=False ise 1 kez)
    Bellek ayrı olarak peak_memory_mb() ile temiz alt süreçte ölçülür.
    Döner: tek koşum başına süre (s), enerji (J), CPU enerjisi (J), fn çıktısı
    """
    t0 = time.perf_counter()
    fn()                                   # ısınma + pilot
    pilot = time.perf_counter() - t0
    reps = 1
    if batch and pilot < TARGET_WINDOW:
        reps = int(min(MAX_REPS, max(1, TARGET_WINDOW / max(pilot, 1e-6))))
    elapsed, e_kwh, cpu_kwh, out = _energy_window(fn, reps)
    return dict(time_s=elapsed / reps,
                energy_J=e_kwh * 3.6e6 / reps,
                cpu_energy_J=cpu_kwh * 3.6e6 / reps,
                reps=reps), out


def evaluate(model, X_te, y_te):
    y_pred = model.predict(X_te)
    if hasattr(model, "predict_proba"):
        score = model.predict_proba(X_te)[:, 1]
    elif hasattr(model, "decision_function"):
        score = model.decision_function(X_te)
    else:
        score = y_pred
    return dict(accuracy=accuracy_score(y_te, y_pred),
                precision=precision_score(y_te, y_pred, zero_division=0),
                recall=recall_score(y_te, y_pred, zero_division=0),
                f1=f1_score(y_te, y_pred, zero_division=0),
                roc_auc=roc_auc_score(y_te, score))


# ---------------------------------------------------------------- DENEY
def run_experiment(name, make_model, X_tr, X_te, y_tr, y_te,
                   fractions=FRACTIONS, repeats=REPEATS, out_csv=None):
    """
    name       : 'LR', 'KNN', ...
    make_model : seed alıp YENİ (eğitilmemiş) model döndüren fonksiyon
    Her satır = (model, veri oranı, tekrar). Sonuçlar CSV'ye eklenerek yazılır.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_csv = out_csv or os.path.join(RESULTS_DIR, f"results_{name}.csv")
    rows = []
    for frac in fractions:
        for r in range(repeats):
            seed = BASE_SEED + r
            set_seed(seed)
            Xs, ys = subsample(X_tr, y_tr, frac, seed)

            holder = {}
            def fit_fn():
                m = make_model(seed)
                m.fit(Xs, ys)
                holder["m"] = m
                return m
            fit_res, model = measure(fit_fn, batch=True)

            pred_res, _ = measure(lambda: model.predict(X_te), batch=True)
            metrics = evaluate(model, X_te, y_te)
            fit_mem = peak_memory_mb("fit", make_model(seed), Xs, ys)
            pred_mem = peak_memory_mb("predict", model, X_te)

            row = dict(model=name, fraction=frac, n_train=len(ys), repeat=r, seed=seed,
                       fit_time_s=fit_res["time_s"], fit_cpu_energy_J=fit_res["cpu_energy_J"],
                       fit_energy_J=fit_res["energy_J"], fit_peak_mb=fit_mem,
                       fit_reps=fit_res["reps"],
                       pred_time_s=pred_res["time_s"], pred_cpu_energy_J=pred_res["cpu_energy_J"],
                       pred_energy_J=pred_res["energy_J"], pred_peak_mb=pred_mem,
                       pred_reps=pred_res["reps"], n_test=len(y_te),
                       model_size_mb=len(pickle.dumps(model)) / 1024 ** 2,
                       **metrics)
            rows.append(row)
            pd.DataFrame([row]).to_csv(out_csv, mode="a", index=False,
                                       header=not os.path.exists(out_csv))
            print(f"[{name}] frac={frac:.2f} rep={r}  fit={row['fit_time_s']:.3f}s "
                  f"pred={row['pred_time_s']*1e3:.2f}ms  E_fit(CPU)={row['fit_cpu_energy_J']:.2f}J  "
                  f"RAM_fit={row['fit_peak_mb']:.1f}MB  F1={row['f1']:.3f}", flush=True)
    return pd.DataFrame(rows)


def hardware_info():
    """Rapordaki 'Deney Ortamı' tablosu için."""
    import platform, sklearn, psutil
    try:
        import codecarbon
        cc = codecarbon.__version__
    except Exception:
        cc = "-"
    return {"OS": platform.platform(), "CPU": platform.processor() or platform.machine(),
            "Physical cores": psutil.cpu_count(logical=False),
            "Logical cores": psutil.cpu_count(logical=True),
            "RAM (GB)": round(psutil.virtual_memory().total / 1024 ** 3, 1),
            "Python": platform.python_version(), "NumPy": np.__version__,
            "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
            "CodeCarbon": cc, "psutil": psutil.__version__}
