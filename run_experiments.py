"""
Deneyleri çalıştırır.

Kullanım:
  python run_experiments.py --models LR KNN            # sadece kendi modellerin
  python run_experiments.py --quick --models SVM       # hızlı deneme (2 oran, 2 tekrar)
  python run_experiments.py                            # FİNAL: tüm modeller, tek bilgisayarda
  python run_experiments.py --synthetic --quick        # internet yoksa sentetik veriyle test

Hiperparametreleri SADECE aşağıdaki MODELS sözlüğünden değiştirin.
"""
import argparse
import json
import os

import measure as M   # ÖNCE bu import edilmeli: tek çekirdek ayarını sklearn'den önce yapar

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


# Adil karşılaştırma için hepsi tek çekirdek (n_jobs=1). Değiştirmeyin.
MODELS = {
    # Kişi 2 - Salih
    "LR":  lambda s: LogisticRegression(max_iter=1000, random_state=s),
    "KNN": lambda s: KNeighborsClassifier(n_neighbors=15, n_jobs=1),
    # Kişi 3 - Halil
    "SVM": lambda s: SVC(kernel="rbf", C=1.0, random_state=s),
    "DT":  lambda s: DecisionTreeClassifier(max_depth=None, random_state=s),
    # Kişi 4 - Onur
    "RF":  lambda s: RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=s),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--quick", action="store_true", help="2 oran x 2 tekrar, kısa pencere")
    p.add_argument("--synthetic", action="store_true", help="Adult yerine sentetik veri")
    a = p.parse_args()

    fractions, repeats = M.FRACTIONS, M.REPEATS
    if a.quick:
        fractions, repeats, M.TARGET_WINDOW = [0.10, 0.25], 2, 2.0

    X_tr, X_te, y_tr, y_te, info = M.load_data(synthetic=a.synthetic)
    os.makedirs(M.RESULTS_DIR, exist_ok=True)
    # Eski sonuçların üstüne EKLENMESİN diye: varsa dur
    old = [n for n in a.models if os.path.exists(os.path.join(M.RESULTS_DIR, f"results_{n}.csv"))]
    if old:
        raise SystemExit(f"HATA: results klasöründe şu modellerin eski sonuçları var: {old}. "
                         f"Önce results klasörünü silin, sonra tekrar çalıştırın.")
    with open(os.path.join(M.RESULTS_DIR, "setup.json"), "w", encoding="utf-8") as f:
        json.dump({"dataset": info, "hardware": M.hardware_info(),
                   "fractions": fractions, "repeats": repeats,
                   "target_window_s": M.TARGET_WINDOW}, f, indent=2, ensure_ascii=False)
    print("Veri:", info)

    for name in a.models:
        M.run_experiment(name, MODELS[name], X_tr, X_te, y_tr, y_te,
                         fractions=fractions, repeats=repeats)


if __name__ == "__main__":
    main()
