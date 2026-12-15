#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BYM303 Algoritma Analizi Projesi - İstatistiksel Analiz ve Görselleştirme Betiği
Hazırlayan: Onur (Random Forest + Grafikler & Deneysel Bulgular)

Bu betik `results/` klasöründeki model ölçüm CSV dosyalarını (`results_*.csv`)
ve deney yapılandırmasını (`setup.json`) okuyarak:
  1. Her model ve veri oranı (%10, %25, %50, %100) için örneklem ortalaması,
     örneklem standart sapması (ddof=1) ve Student-t dağılımına dayalı
     (df = k - 1 = 4, t_0.975,4 = 2.7764) %95 güven aralığı (%95 GA) tablolarını
     CSV, Markdown ve IEEE LaTeX (booktabs) formatlarında üretir.
     (Not: k=5 tekrar için Wilcoxon işaretli sıra testinin ulaşabileceği en küçük
      çift yönlü p-değeri 2 / 2^5 = 0.0625 > 0.05 olduğundan parametrik olmayan
      hipotez testi uygulanmamış; ortalama ± std ve %95 GA raporlanmıştır.)
  2. Deneysel ölçeklenme üslerini (log-log doğrusal regresyon eğimi alpha:
     M(n) ~ n^alpha) ve CodeCarbon efektif CPU gücünü (P_CPU = E_CPU / T) hesaplar.
  3. IEEE yayın kalitesinde (300 DPI PNG + vektörel PDF), renk körü dostu
     (Okabe-Ito paleti + ayırt edici işaretçi/çizgi stilleri) ölçeklenme ve
     ödünleşim (trade-off) grafiklerini üretir.

Kullanım:
    python analyze.py
    python analyze.py --results-dir results --output-dir analysis_output
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats


# Sabit model sıralaması ve görsel kimlik (Okabe-Ito renk körü dostu palet)
MODEL_ORDER: List[str] = ["LR", "KNN", "SVM", "DT", "RF"]

MODEL_LABELS_TR: Dict[str, str] = {
    "LR": "Logistic Regression (LR)",
    "KNN": "K-Nearest Neighbors (KNN)",
    "SVM": "Support Vector Machine (SVM)",
    "DT": "Decision Tree (DT)",
    "RF": "Random Forest (RF)",
}

MODEL_STYLES: Dict[str, Dict[str, object]] = {
    "LR":  {"color": "#0072B2", "marker": "o", "linestyle": "-",  "zorder": 4},
    "KNN": {"color": "#E69F00", "marker": "s", "linestyle": "--", "zorder": 4},
    "SVM": {"color": "#D55E00", "marker": "^", "linestyle": "-.", "zorder": 5},
    "DT":  {"color": "#009E73", "marker": "D", "linestyle": ":",  "zorder": 4},
    "RF":  {"color": "#CC79A7", "marker": "P", "linestyle": "-",  "zorder": 6},
}

# Ana ve yardımcı metrik tanımları
# Not: Proje yönergesi gereği enerji için fit_cpu_energy_J ve pred_cpu_energy_J,
# bellek için fit_peak_mb ve pred_peak_mb ana metrik olarak kullanılmaktadır.
CORE_METRICS: List[Tuple[str, str, str]] = [
    ("fit_time_s", "Eğitim Süresi", "s"),
    ("pred_time_s", "Tahmin Süresi", "s"),
    ("fit_cpu_energy_J", "Eğitim CPU Enerjisi", "J"),
    ("pred_cpu_energy_J", "Tahmin CPU Enerjisi", "J"),
    ("total_cpu_energy_J", "Toplam CPU Enerjisi", "J"),
    ("fit_peak_mb", "Eğitim Tepe Bellek", "MB"),
    ("pred_peak_mb", "Tahmin Tepe Bellek", "MB"),
    ("model_size_mb", "Model Boyutu", "MB"),
    ("f1", "F1-Skoru", ""),
    ("accuracy", "Doğruluk (Accuracy)", ""),
    ("roc_auc", "ROC-AUC", ""),
]


def configure_matplotlib_ieee() -> None:
    """IEEE konferans bildirisi uyumlu, temiz ve okunaklı Matplotlib ayarları."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "figure.titlesize": 11.5,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def load_results(results_dir: Path) -> Tuple[pd.DataFrame, Dict]:
    """`results/results_*.csv` ve varsa `results/setup.json` dosyalarını okur."""
    csv_paths = sorted(glob.glob(str(results_dir / "results_*.csv")))
    if not csv_paths:
        raise FileNotFoundError(
            f"'{results_dir}' klasöründe 'results_*.csv' dosyası bulunamadı."
        )

    frames = []
    for path in csv_paths:
        df_part = pd.read_csv(path)
        frames.append(df_part)

    df = pd.concat(frames, ignore_index=True)

    required_cols = {
        "model", "fraction", "n_train", "repeat",
        "fit_time_s", "pred_time_s",
        "fit_cpu_energy_J", "pred_cpu_energy_J",
        "fit_peak_mb", "pred_peak_mb",
        "f1",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV dosyalarında eksik zorunlu sütunlar var: {sorted(missing)}")

    # Türetilmiş yardımcı metrikler (ana metrikleri değiştirmeden eklenir)
    df["total_time_s"] = df["fit_time_s"] + df["pred_time_s"]
    df["total_cpu_energy_J"] = df["fit_cpu_energy_J"] + df["pred_cpu_energy_J"]
    df["fit_cpu_power_W"] = df["fit_cpu_energy_J"] / df["fit_time_s"]
    df["pred_cpu_power_W"] = df["pred_cpu_energy_J"] / df["pred_time_s"]

    # Bilinen modelleri standart sırada, varsa ek modelleri sonda tut
    present_models = [m for m in MODEL_ORDER if m in set(df["model"].unique())]
    extra_models = sorted(set(df["model"].unique()) - set(present_models))
    ordered_models = present_models + extra_models
    df["model"] = pd.Categorical(df["model"], categories=ordered_models, ordered=True)
    df = df.sort_values(["model", "fraction", "repeat"]).reset_index(drop=True)

    setup_info: Dict = {}
    setup_path = results_dir / "setup.json"
    if setup_path.exists():
        with open(setup_path, "r", encoding="utf-8") as f:
            setup_info = json.load(f)

    return df, setup_info


def compute_ci95_stats(values: pd.Series) -> Dict[str, float]:
    """
    Örneklem ortalaması, standart sapma (ddof=1) ve Student-t %95 güven aralığı.
    k=5 tekrar için df = 4 ve t_{0.975, 4} = 2.776445 kullanılır.
    """
    arr = values.dropna().to_numpy(dtype=float)
    k = len(arr)
    if k == 0:
        return {
            "count": 0, "mean": np.nan, "std": np.nan,
            "se": np.nan, "ci95_half": np.nan,
            "ci95_low": np.nan, "ci95_high": np.nan,
        }
    mean = float(np.mean(arr))
    if k == 1:
        return {
            "count": 1, "mean": mean, "std": 0.0,
            "se": 0.0, "ci95_half": 0.0,
            "ci95_low": mean, "ci95_high": mean,
        }
    std = float(np.std(arr, ddof=1))
    se = std / np.sqrt(k)
    t_crit = float(stats.t.ppf(0.975, df=k - 1))
    half = t_crit * se
    return {
        "count": k,
        "mean": mean,
        "std": std,
        "se": float(se),
        "ci95_half": float(half),
        "ci95_low": float(mean - half),
        "ci95_high": float(mean + half),
    }


def build_summary_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Her (model, fraction) çifti ve her metrik için özet istatistik tablosu üretir."""
    available_metrics = [m for m, _, _ in CORE_METRICS if m in df.columns]
    rows: List[Dict[str, object]] = []

    for (model, fraction), group in df.groupby(["model", "fraction"], observed=True):
        n_train = int(group["n_train"].iloc[0])
        n_test = int(group["n_test"].iloc[0]) if "n_test" in group.columns else np.nan
        base_row: Dict[str, object] = {
            "model": str(model),
            "fraction": float(fraction),
            "n_train": n_train,
            "n_test": n_test,
            "repeats": int(len(group)),
        }
        for metric in available_metrics:
            st = compute_ci95_stats(group[metric])
            base_row[f"{metric}_mean"] = st["mean"]
            base_row[f"{metric}_std"] = st["std"]
            base_row[f"{metric}_ci95_half"] = st["ci95_half"]
            base_row[f"{metric}_ci95_low"] = st["ci95_low"]
            base_row[f"{metric}_ci95_high"] = st["ci95_high"]
        rows.append(base_row)

    return pd.DataFrame(rows)


def compute_scaling_and_power(df: pd.DataFrame) -> pd.DataFrame:
    """
    Her model için:
      - Log-log ölçeklenme eğimi alpha (log(M) = alpha * log(n_train) + c) ve R^2
      - Efektif CPU gücü (fit_cpu_power_W ve pred_cpu_power_W ortalama ± std)
    hesaplar.
    """
    metrics_for_slope = [
        "fit_time_s", "pred_time_s",
        "fit_cpu_energy_J", "pred_cpu_energy_J",
        "fit_peak_mb", "pred_peak_mb", "model_size_mb",
    ]
    metrics_for_slope = [m for m in metrics_for_slope if m in df.columns]

    rows: List[Dict[str, object]] = []
    for model, group in df.groupby("model", observed=True):
        means = group.groupby("n_train")[metrics_for_slope].mean().sort_index()
        x = np.log(means.index.to_numpy(dtype=float))

        row: Dict[str, object] = {"model": str(model)}
        for m in metrics_for_slope:
            y_raw = means[m].to_numpy(dtype=float)
            if len(x) >= 2 and np.all(y_raw > 0):
                res = stats.linregress(x, np.log(y_raw))
                row[f"{m}_alpha"] = float(res.slope)
                row[f"{m}_r2"] = float(res.rvalue ** 2)
            else:
                row[f"{m}_alpha"] = np.nan
                row[f"{m}_r2"] = np.nan

        row["fit_power_W_mean"] = float(group["fit_cpu_power_W"].mean())
        row["fit_power_W_std"] = float(group["fit_cpu_power_W"].std(ddof=1))
        row["pred_power_W_mean"] = float(group["pred_cpu_power_W"].mean())
        row["pred_power_W_std"] = float(group["pred_cpu_power_W"].std(ddof=1))
        rows.append(row)

    return pd.DataFrame(rows)


def fmt_adaptive(val: float, is_score: bool = False) -> str:
    """Büyüklük mertebesine göre anlamlı basamak kaybı olmadan sayı biçimlendirir."""
    if np.isnan(val):
        return "-"
    if is_score:
        return f"{val:.4f}"
    abs_v = abs(val)
    if abs_v == 0.0:
        return "0.0000"
    if abs_v < 0.01:
        return f"{val:.4f}"
    if abs_v < 1.0:
        return f"{val:.3f}"
    if abs_v < 100.0:
        return f"{val:.2f}"
    return f"{val:.1f}"


def fmt_mean_std_ci(
    row: pd.Series, metric: str, is_score: bool = False, include_bounds: bool = True
) -> str:
    """`Ortalama ± Std [GA_alt, GA_üst]` veya `Ortalama ± Std (±GA)` biçimi üretir."""
    mean = float(row[f"{metric}_mean"])
    std = float(row[f"{metric}_std"])
    low = float(row[f"{metric}_ci95_low"])
    high = float(row[f"{metric}_ci95_high"])
    half = float(row[f"{metric}_ci95_half"])

    m_s = fmt_adaptive(mean, is_score=is_score)
    s_s = fmt_adaptive(std, is_score=is_score)
    if include_bounds:
        l_s = fmt_adaptive(low, is_score=is_score)
        h_s = fmt_adaptive(high, is_score=is_score)
        return f"{m_s} ± {s_s} [{l_s}, {h_s}]"
    h_half = fmt_adaptive(half, is_score=is_score)
    return f"{m_s} ± {s_s} (±{h_half})"


def export_tables(
    summary_df: pd.DataFrame,
    scaling_df: pd.DataFrame,
    tables_dir: Path,
) -> None:
    """Özet tabloları CSV, Markdown ve IEEE LaTeX formatlarında dışa aktarır."""
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1) Tam sayısal CSV
    summary_df.to_csv(tables_dir / "summary_statistics_full.csv", index=False)
    scaling_df.to_csv(tables_dir / "scaling_and_power_summary.csv", index=False)

    # 2) İnsan okunabilir biçimlendirilmiş CSV
    formatted_rows = []
    for _, r in summary_df.iterrows():
        f_row: Dict[str, object] = {
            "Model": r["model"],
            "Veri_Orani": f"%{int(round(r['fraction'] * 100))}",
            "n_train": int(r["n_train"]),
            "Egitim_Suresi_s": fmt_mean_std_ci(r, "fit_time_s"),
            "Tahmin_Suresi_s": fmt_mean_std_ci(r, "pred_time_s"),
            "Egitim_CPU_Enerji_J": fmt_mean_std_ci(r, "fit_cpu_energy_J"),
            "Tahmin_CPU_Enerji_J": fmt_mean_std_ci(r, "pred_cpu_energy_J"),
            "Egitim_Tepe_RAM_MB": fmt_mean_std_ci(r, "fit_peak_mb"),
            "Tahmin_Tepe_RAM_MB": fmt_mean_std_ci(r, "pred_peak_mb"),
            "F1_Skoru": fmt_mean_std_ci(r, "f1", is_score=True),
        }
        if "model_size_mb_mean" in r:
            f_row["Model_Boyutu_MB"] = fmt_mean_std_ci(r, "model_size_mb")
        if "roc_auc_mean" in r:
            f_row["ROC_AUC"] = fmt_mean_std_ci(r, "roc_auc", is_score=True)
        formatted_rows.append(f_row)

    formatted_df = pd.DataFrame(formatted_rows)
    formatted_df.to_csv(
        tables_dir / "summary_formatted.csv", index=False, encoding="utf-8-sig"
    )

    # 3) Markdown Özet Rapor Tabloları
    md_lines: List[str] = [
        "# BYM303 Deneysel Sonuç Tabloları (Ortalama ± Std ve %95 Güven Aralığı)",
        "",
        "> **İstatistiksel Not:** Her hücre $k=5$ bağımsız tekrar üzerinden `Ortalama ± Std [%95 GA Alt, %95 GA Üst]` biçiminde raporlanmıştır. "
        "%95 güven aralığı Student-$t$ dağılımı ($df = 4$, $t_{0.975,4} = 2.7764$) kullanılarak $\\bar{x} \\pm t_{0.975,4} \\cdot (s/\\sqrt{5})$ formülüyle hesaplanmıştır.",
        "",
        "## 1. Süre ve CPU Enerji Tüketimi (Tüm Veri Oranları)",
        "",
        "| Model | Oran | $n_{\\text{eğitim}}$ | Eğitim Süresi (s) | Tahmin Süresi (s) | Eğitim CPU Enerjisi (J) | Tahmin CPU Enerjisi (J) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in summary_df.iterrows():
        md_lines.append(
            f"| **{r['model']}** | %{int(round(r['fraction']*100))} | {int(r['n_train'])} | "
            f"{fmt_mean_std_ci(r, 'fit_time_s')} | {fmt_mean_std_ci(r, 'pred_time_s')} | "
            f"{fmt_mean_std_ci(r, 'fit_cpu_energy_J')} | {fmt_mean_std_ci(r, 'pred_cpu_energy_J')} |"
        )

    md_lines.extend([
        "",
        "## 2. Bellek Kullanımı, Model Boyutu ve Sınıflandırma Başarımı (Tüm Veri Oranları)",
        "",
        "| Model | Oran | $n_{\\text{eğitim}}$ | Eğitim Tepe RAM (MB) | Tahmin Tepe RAM (MB) | Model Boyutu (MB) | F1-Skoru | ROC-AUC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in summary_df.iterrows():
        ms_str = fmt_mean_std_ci(r, "model_size_mb") if "model_size_mb_mean" in r else "-"
        auc_str = fmt_mean_std_ci(r, "roc_auc", is_score=True) if "roc_auc_mean" in r else "-"
        md_lines.append(
            f"| **{r['model']}** | %{int(round(r['fraction']*100))} | {int(r['n_train'])} | "
            f"{fmt_mean_std_ci(r, 'fit_peak_mb')} | {fmt_mean_std_ci(r, 'pred_peak_mb')} | "
            f"{ms_str} | {fmt_mean_std_ci(r, 'f1', is_score=True)} | {auc_str} |"
        )

    md_lines.extend([
        "",
        "## 3. Deneysel Ölçeklenme Üsleri ($\\hat{\\alpha}$: $M(n) \\propto n^{\\hat{\\alpha}}$) ve Efektif CPU Gücü",
        "",
        "| Model | $\\hat{\\alpha}_{\\text{fit\\_time}}$ | $\\hat{\\alpha}_{\\text{pred\\_time}}$ | $\\hat{\\alpha}_{\\text{fit\\_energy}}$ | $\\hat{\\alpha}_{\\text{pred\\_energy}}$ | $\\hat{\\alpha}_{\\text{fit\\_RAM}}$ | $\\hat{\\alpha}_{\\text{model\\_size}}$ | Eğitim Gücü (W) | Tahmin Gücü (W) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in scaling_df.iterrows():
        ms_a = f"{r['model_size_mb_alpha']:.2f}" if "model_size_mb_alpha" in r and not np.isnan(r["model_size_mb_alpha"]) else "-"
        md_lines.append(
            f"| **{r['model']}** | {r['fit_time_s_alpha']:.2f} | {r['pred_time_s_alpha']:.2f} | "
            f"{r['fit_cpu_energy_J_alpha']:.2f} | {r['pred_cpu_energy_J_alpha']:.2f} | "
            f"{r['fit_peak_mb_alpha']:.2f} | {ms_a} | "
            f"{r['fit_power_W_mean']:.2f} ± {r['fit_power_W_std']:.2f} | "
            f"{r['pred_power_W_mean']:.2f} ± {r['pred_power_W_std']:.2f} |"
        )

    (tables_dir / "summary_tables.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 4) IEEE LaTeX Tablosu (AISCI 2027 çift sütun şablonuna doğrudan yapıştırılabilir)
    tex_lines: List[str] = [
        "% BYM303 - IEEE Konferans Şablonu (AISCI 2027) Uyumlu LaTeX Tabloları",
        "% Gerekli paket: \\usepackage{booktabs}",
        "",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Modellerin Veri Oranlarına Göre Süre, CPU Enerjisi, Tepe Bellek ve F1-Skoru Karşılaştırması (Ortalama $\\pm$ Std [$\\pm$%95 GA Yarı-Genişliği], $k=5$)}",
        "\\label{tab:full_results}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llrrrrrrr}",
        "\\toprule",
        "Model & Oran ($n_{\\text{eğitim}}$) & Eğitim Süresi (s) & Tahmin Süresi (s) & Eğitim Enerjisi (J) & Tahmin Enerjisi (J) & Eğitim RAM (MB) & Tahmin RAM (MB) & F1-Skoru \\\\",
        "\\midrule",
    ]
    models_list = list(summary_df["model"].unique())
    for idx_m, m in enumerate(models_list):
        sub = summary_df[summary_df["model"] == m]
        for _, r in sub.iterrows():
            frac_lbl = f"\\%{int(round(r['fraction']*100))} ({int(r['n_train'])})"
            cells = [
                str(m),
                frac_lbl,
                fmt_mean_std_ci(r, "fit_time_s", include_bounds=False).replace("±", "$\\pm$"),
                fmt_mean_std_ci(r, "pred_time_s", include_bounds=False).replace("±", "$\\pm$"),
                fmt_mean_std_ci(r, "fit_cpu_energy_J", include_bounds=False).replace("±", "$\\pm$"),
                fmt_mean_std_ci(r, "pred_cpu_energy_J", include_bounds=False).replace("±", "$\\pm$"),
                fmt_mean_std_ci(r, "fit_peak_mb", include_bounds=False).replace("±", "$\\pm$"),
                fmt_mean_std_ci(r, "pred_peak_mb", include_bounds=False).replace("±", "$\\pm$"),
                fmt_mean_std_ci(r, "f1", is_score=True, include_bounds=False).replace("±", "$\\pm$"),
            ]
            tex_lines.append(" & ".join(cells) + " \\\\")
        if idx_m < len(models_list) - 1:
            tex_lines.append("\\midrule")

    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
        "",
    ])
    (tables_dir / "ieee_tables_tr.tex").write_text("\n".join(tex_lines), encoding="utf-8")


def _tr(text: str) -> str:
    """Sayısal metinde ondalık ayırıcıyı Türkçe biçime (virgül) çevirir."""
    return text.replace(".", ",")


def _apply_decimal_comma(fig: plt.Figure) -> None:
    """Doğrusal eksenlerdeki otomatik tik etiketlerinde ondalık virgül kullanır."""
    fmt = mticker.FuncFormatter(lambda v, _p: _tr(f"{v:g}"))
    for ax in fig.axes:
        for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
            if scale == "linear" and isinstance(axis.get_major_formatter(), mticker.ScalarFormatter):
                axis.set_major_formatter(fmt)


def _save_fig(fig: plt.Figure, figures_dir: Path, stem: str) -> None:
    """Figürü hem 300 DPI PNG hem de vektörel PDF olarak kaydeder."""
    _apply_decimal_comma(fig)
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(figures_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _add_shared_legend(fig: plt.Figure, models: List[str], y_pos: float = 1.03) -> None:
    handles = []
    for m in models:
        st = MODEL_STYLES.get(m, {"color": "#333333", "marker": "o", "linestyle": "-"})
        handles.append(
            Line2D(
                [0], [0],
                color=st["color"],
                marker=st["marker"],
                linestyle=st["linestyle"],
                linewidth=1.9,
                markersize=6.5,
                label=MODEL_LABELS_TR.get(m, m),
            )
        )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, y_pos),
        ncol=min(len(models), 3),
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
    )


def _format_n_train_axis(ax: plt.Axes, n_values: np.ndarray, fractions: np.ndarray, log_x: bool = True) -> None:
    if log_x:
        ax.set_xscale("log")
        ax.minorticks_off()
    ax.set_xticks(n_values)
    tick_labels = [
        f"{int(n):,}".replace(",", ".") + f"\n(%{int(round(f*100))})"
        for n, f in zip(n_values, fractions)
    ]
    ax.set_xticklabels(tick_labels, fontsize=8)


def plot_scaling_time_and_energy(summary_df: pd.DataFrame, figures_dir: Path) -> None:
    """
    Şekil 1: Veri boyutuna göre (a) Eğitim süresi, (b) Tahmin süresi,
    (c) Eğitim CPU enerjisi ve (d) Tahmin CPU enerjisi ölçeklenme eğrileri (Log-Log, %95 GA).
    4 büyüklük mertebesine yayılan farkların tüm modellerde okunabilmesi için log-log eksen kullanılır.
    """
    models = list(summary_df["model"].unique())
    ref = summary_df[summary_df["model"] == models[0]].sort_values("n_train")
    n_vals = ref["n_train"].to_numpy()
    fracs = ref["fraction"].to_numpy()

    panels = [
        ("fit_time_s", "(a) Eğitim Süresi Ölçeklenmesi", "Eğitim Süresi (s) [log]", True),
        ("pred_time_s", "(b) Tahmin Süresi Ölçeklenmesi", "Tahmin Süresi (s) [log]", True),
        ("fit_cpu_energy_J", "(c) Eğitim CPU Enerjisi Ölçeklenmesi", "Eğitim CPU Enerjisi (J) [log]", True),
        ("pred_cpu_energy_J", "(d) Tahmin CPU Enerjisi Ölçeklenmesi", "Tahmin CPU Enerjisi (J) [log]", True),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.8))
    for ax, (metric, title, ylabel, log_y) in zip(axes.flat, panels):
        for m in models:
            sub = summary_df[summary_df["model"] == m].sort_values("n_train")
            st = MODEL_STYLES.get(m, {"color": "#333333", "marker": "o", "linestyle": "-", "zorder": 3})
            x = sub["n_train"].to_numpy(dtype=float)
            y = sub[f"{metric}_mean"].to_numpy(dtype=float)
            ci = sub[f"{metric}_ci95_half"].to_numpy(dtype=float)

            ax.plot(
                x, y,
                color=st["color"],
                marker=st["marker"],
                linestyle=st["linestyle"],
                linewidth=1.9,
                markersize=6,
                zorder=st["zorder"],
                label=m,
            )
            low = np.maximum(y - ci, y * 1e-3 if log_y else 0.0)
            high = y + ci
            ax.fill_between(x, low, high, color=st["color"], alpha=0.16, zorder=st["zorder"] - 1)
            ax.errorbar(
                x, y, yerr=[y - low, high - y],
                fmt="none", ecolor=st["color"], elinewidth=1.1, capsize=3, alpha=0.85,
                zorder=st["zorder"],
            )

        if log_y:
            ax.set_yscale("log")
        _format_n_train_axis(ax, n_vals, fracs, log_x=True)
        ax.set_title(title)
        ax.set_xlabel("Eğitim Örnek Sayısı $n_{\\mathrm{eğitim}}$ (Veri Oranı)")
        ax.set_ylabel(ylabel)

    _add_shared_legend(fig, models, y_pos=1.05)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, figures_dir, "fig1_scaling_time_energy_log")


def plot_scaling_memory_and_f1(summary_df: pd.DataFrame, figures_dir: Path) -> None:
    """
    Şekil 2: Veri boyutuna göre (a) Eğitim tepe RAM, (b) Tahmin tepe RAM,
    (c) Model boyutu (MB) ve (d) F1-skoru öğrenme eğrileri (%95 GA).
    """
    models = list(summary_df["model"].unique())
    ref = summary_df[summary_df["model"] == models[0]].sort_values("n_train")
    n_vals = ref["n_train"].to_numpy()
    fracs = ref["fraction"].to_numpy()

    panels = [
        ("fit_peak_mb", "(a) Eğitim Tepe Bellek Kullanımı", "Eğitim Tepe RAM (MB) [log]", True),
        ("pred_peak_mb", "(b) Tahmin Tepe Bellek Kullanımı", "Tahmin Tepe RAM (MB) [log]", True),
        ("model_size_mb", "(c) Serileştirilmiş Model Boyutu", "Model Boyutu (MB) [log]", True),
        ("f1", "(d) Veri Boyutuna Göre F1-Skoru", "F1-Skoru", False),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.8))
    for ax, (metric, title, ylabel, log_y) in zip(axes.flat, panels):
        if f"{metric}_mean" not in summary_df.columns:
            ax.set_visible(False)
            continue
        for m in models:
            sub = summary_df[summary_df["model"] == m].sort_values("n_train")
            st = MODEL_STYLES.get(m, {"color": "#333333", "marker": "o", "linestyle": "-", "zorder": 3})
            x = sub["n_train"].to_numpy(dtype=float)
            y = sub[f"{metric}_mean"].to_numpy(dtype=float)
            ci = sub[f"{metric}_ci95_half"].to_numpy(dtype=float)

            ax.plot(
                x, y,
                color=st["color"],
                marker=st["marker"],
                linestyle=st["linestyle"],
                linewidth=1.9,
                markersize=6,
                zorder=st["zorder"],
            )
            low = np.maximum(y - ci, y * 1e-2 if log_y else 0.0)
            high = y + ci
            ax.fill_between(x, low, high, color=st["color"], alpha=0.16, zorder=st["zorder"] - 1)
            ax.errorbar(
                x, y, yerr=[y - low, high - y],
                fmt="none", ecolor=st["color"], elinewidth=1.1, capsize=3, alpha=0.85,
                zorder=st["zorder"],
            )

        if log_y:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0.575, 0.682)
        _format_n_train_axis(ax, n_vals, fracs, log_x=True)
        ax.set_title(title)
        ax.set_xlabel("Eğitim Örnek Sayısı $n_{\\mathrm{eğitim}}$ (Veri Oranı)")
        ax.set_ylabel(ylabel)

    _add_shared_legend(fig, models, y_pos=1.05)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, figures_dir, "fig2_scaling_memory_f1")



def plot_scaling_combined(summary_df: pd.DataFrame, figures_dir: Path) -> None:
    """
    Rapor için birleşik ölçeklenme şekli (2x4, tam sayfa genişliği):
    üst satır süre ve CPU enerjisi, alt satır tepe bellek, model boyutu ve F1 (log-log, %95 GA).
    Şekil 1 ve Şekil 2'deki sekiz paneli tek şekilde toplar.
    """
    models = list(summary_df["model"].unique())
    ref = summary_df[summary_df["model"] == models[0]].sort_values("n_train")
    n_vals = ref["n_train"].to_numpy()
    fracs = ref["fraction"].to_numpy()

    panels = [
        ("fit_time_s", "(a) Eğitim süresi (s)", True),
        ("pred_time_s", "(b) Tahmin süresi (s)", True),
        ("fit_cpu_energy_J", "(c) Eğitim CPU enerjisi (J)", True),
        ("pred_cpu_energy_J", "(d) Tahmin CPU enerjisi (J)", True),
        ("fit_peak_mb", "(e) Eğitim tepe RAM (MB)", True),
        ("pred_peak_mb", "(f) Tahmin tepe RAM (MB)", True),
        ("model_size_mb", "(g) Model boyutu (MB)", True),
        ("f1", "(h) F1", False),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(14.0, 6.4))
    for ax, (metric, title, log_y) in zip(axes.flat, panels):
        if f"{metric}_mean" not in summary_df.columns:
            ax.set_visible(False)
            continue
        for m in models:
            sub = summary_df[summary_df["model"] == m].sort_values("n_train")
            st = MODEL_STYLES.get(m, {"color": "#333333", "marker": "o", "linestyle": "-", "zorder": 3})
            x = sub["n_train"].to_numpy(dtype=float)
            y = sub[f"{metric}_mean"].to_numpy(dtype=float)
            ci = sub[f"{metric}_ci95_half"].to_numpy(dtype=float)
            ax.plot(x, y, color=st["color"], marker=st["marker"], linestyle=st["linestyle"],
                    linewidth=1.8, markersize=5.5, zorder=st["zorder"])
            low = np.maximum(y - ci, y * 1e-2 if log_y else 0.0)
            high = y + ci
            ax.fill_between(x, low, high, color=st["color"], alpha=0.16, zorder=st["zorder"] - 1)
            ax.errorbar(x, y, yerr=[y - low, high - y], fmt="none", ecolor=st["color"],
                        elinewidth=1.0, capsize=2.5, alpha=0.85, zorder=st["zorder"])
        if log_y:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0.575, 0.682)
        _format_n_train_axis(ax, n_vals, fracs, log_x=True)
        ax.set_title(title, fontsize=11.5)
        ax.tick_params(axis="y", labelsize=9.5)

    fig.supxlabel("Eğitim örnek sayısı $n$ (veri oranı)", fontsize=11)
    _add_shared_legend(fig, models, y_pos=1.06)
    fig.legends[-1].set_ncols(len(models)) if hasattr(fig.legends[-1], "set_ncols") else None
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _save_fig(fig, figures_dir, "fig_scaling_combined")

def plot_scaling_linear_overview(summary_df: pd.DataFrame, figures_dir: Path) -> None:
    """
    Şekil 3: Lineer eksende süper-lineer (SVM O(n^2.3)) ve doğrusal (KNN, RF) büyümeyi
    doğrudan görselleştiren 2x2 özet paneli (Eğitim Süresi, Tahmin Süresi, Eğitim Enerjisi, Eğitim RAM).
    """
    models = list(summary_df["model"].unique())
    ref = summary_df[summary_df["model"] == models[0]].sort_values("n_train")
    n_vals = ref["n_train"].to_numpy()
    fracs = ref["fraction"].to_numpy()

    panels = [
        ("fit_time_s", "(a) Eğitim Süresi (Lineer Eksen)", "Eğitim Süresi (s)"),
        ("pred_time_s", "(b) Tahmin Süresi (Lineer Eksen)", "Tahmin Süresi (s)"),
        ("fit_cpu_energy_J", "(c) Eğitim CPU Enerjisi (Lineer Eksen)", "Eğitim CPU Enerjisi (J)"),
        ("fit_peak_mb", "(d) Eğitim Tepe RAM (Lineer Eksen)", "Eğitim Tepe RAM (MB)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.8))
    for ax, (metric, title, ylabel) in zip(axes.flat, panels):
        for m in models:
            sub = summary_df[summary_df["model"] == m].sort_values("n_train")
            st = MODEL_STYLES.get(m, {"color": "#333333", "marker": "o", "linestyle": "-", "zorder": 3})
            x = sub["n_train"].to_numpy(dtype=float)
            y = sub[f"{metric}_mean"].to_numpy(dtype=float)
            ci = sub[f"{metric}_ci95_half"].to_numpy(dtype=float)

            ax.plot(
                x, y,
                color=st["color"],
                marker=st["marker"],
                linestyle=st["linestyle"],
                linewidth=1.9,
                markersize=6,
                zorder=st["zorder"],
            )
            low = np.maximum(y - ci, 0.0)
            high = y + ci
            ax.fill_between(x, low, high, color=st["color"], alpha=0.16)
            ax.errorbar(
                x, y, yerr=[y - low, high - y],
                fmt="none", ecolor=st["color"], elinewidth=1.1, capsize=3, alpha=0.85,
            )

        _format_n_train_axis(ax, n_vals, fracs, log_x=False)
        ax.set_title(title)
        ax.set_xlabel("Eğitim Örnek Sayısı $n_{\\mathrm{eğitim}}$ (Veri Oranı)")
        ax.set_ylabel(ylabel)

    _add_shared_legend(fig, models, y_pos=1.05)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, figures_dir, "fig3_scaling_linear_overview")


def _compute_pareto_frontier(energies: np.ndarray, f1s: np.ndarray) -> List[int]:
    """Enerjiyi minimize, F1-skorunu maksimize eden Pareto-optimal noktaların indeksleri."""
    order = np.argsort(energies)
    pareto_idx: List[int] = []
    best_f1 = -np.inf
    for idx in order:
        if f1s[idx] > best_f1 + 1e-6:
            pareto_idx.append(int(idx))
            best_f1 = f1s[idx]
    return pareto_idx


def plot_tradeoff_energy_f1(summary_df: pd.DataFrame, figures_dir: Path) -> None:
    """
    Şekil 4: Çok boyutlu Enerji - F1 - Bellek/Model Boyutu Ödünleşim (Trade-off) Grafiği (%100 Veri).
      Panel (a): Eğitim CPU Enerjisi vs F1-Skoru (Balon alanı ~ Eğitim Tepe RAM `fit_peak_mb`)
      Panel (b): Tahmin CPU Enerjisi vs F1-Skoru (Balon alanı ~ Model Boyutu `model_size_mb`)
    Enerjiyi yalnızca süreye indirgememek için her modelin tepe RAM ve model boyutu da
    balon büyüklüğü ve doğrudan veri etiketleriyle aynı düzlemde gösterilir.
    """
    max_frac = float(summary_df["fraction"].max())
    sub = summary_df[summary_df["fraction"] == max_frac].copy().reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 5.0))

    # --- Panel (a): Eğitim CPU Enerjisi vs F1 (Balon: fit_peak_mb) ---
    e_fit = sub["fit_cpu_energy_J_mean"].to_numpy(dtype=float)
    e_fit_ci = sub["fit_cpu_energy_J_ci95_half"].to_numpy(dtype=float)
    f1_m = sub["f1_mean"].to_numpy(dtype=float)
    f1_ci = sub["f1_ci95_half"].to_numpy(dtype=float)
    ram_fit = sub["fit_peak_mb_mean"].to_numpy(dtype=float)

    # Balon alanlarını görsel olarak ayırt edilebilir aralığa ölçekle
    sizes_fit = 95.0 + 520.0 * np.sqrt(ram_fit / np.max(ram_fit))

    offsets_a = {
        "KNN": (12, -14, "left"),
        "LR":  (-10, 14, "right"),
        "DT":  (12, 6, "left"),
        "RF":  (0, 22, "center"),
        "SVM": (8, -32, "right"),
    }

    for i, r in sub.iterrows():
        m = str(r["model"])
        st = MODEL_STYLES.get(m, {"color": "#333333", "marker": "o"})
        ax1.scatter(
            e_fit[i], f1_m[i],
            s=sizes_fit[i],
            color=st["color"],
            alpha=0.78,
            edgecolors="#222222",
            linewidths=1.2,
            zorder=5,
        )
        ax1.errorbar(
            e_fit[i], f1_m[i],
            xerr=e_fit_ci[i], yerr=f1_ci[i],
            fmt="none", ecolor="#222222", elinewidth=1.1, capsize=3, zorder=6,
        )
        dx, dy, ha = offsets_a.get(m, (8, 8, "left"))
        label_txt = f"{m}\n(" + _tr(f"{e_fit[i]:.2f}") + " J | " + _tr(f"{ram_fit[i]:.1f}") + " MB RAM)"
        ax1.annotate(
            label_txt,
            xy=(e_fit[i], f1_m[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.0,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=st["color"], alpha=0.90),
            zorder=7,
        )

    p_idx_a = _compute_pareto_frontier(e_fit, f1_m)
    ax1.plot(
        e_fit[p_idx_a], f1_m[p_idx_a],
        linestyle="--", color="#444444", linewidth=1.3, alpha=0.8, zorder=3,
        label="Pareto Sınırı (Düşük Enerji, Yüksek F1)",
    )
    ax1.set_xscale("log")
    ax1.set_xlim(0.04, 4500)
    ax1.set_ylim(0.610, 0.678)
    ax1.set_title("(a) Eğitim CPU Enerjisi – F1 – Eğitim Tepe RAM")
    ax1.set_xlabel("Eğitim CPU Enerjisi (J) [log eksen]")
    ax1.set_ylabel("Test F1-Skoru (%100 Eğitim Verisi)")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.0)

    # --- Panel (b): Tahmin CPU Enerjisi vs F1 (Balon: model_size_mb) ---
    e_pred = sub["pred_cpu_energy_J_mean"].to_numpy(dtype=float)
    e_pred_ci = sub["pred_cpu_energy_J_ci95_half"].to_numpy(dtype=float)
    msize = (
        sub["model_size_mb_mean"].to_numpy(dtype=float)
        if "model_size_mb_mean" in sub.columns
        else sub["pred_peak_mb_mean"].to_numpy(dtype=float)
    )
    sizes_pred = 95.0 + 520.0 * np.sqrt(msize / np.max(msize))

    offsets_b = {
        "LR":  (10, -16, "left"),
        "DT":  (12, 8, "left"),
        "RF":  (0, 22, "center"),
        "KNN": (-12, -18, "right"),
        "SVM": (6, -30, "right"),
    }

    for i, r in sub.iterrows():
        m = str(r["model"])
        st = MODEL_STYLES.get(m, {"color": "#333333", "marker": "o"})
        ax2.scatter(
            e_pred[i], f1_m[i],
            s=sizes_pred[i],
            color=st["color"],
            alpha=0.78,
            edgecolors="#222222",
            linewidths=1.2,
            zorder=5,
        )
        ax2.errorbar(
            e_pred[i], f1_m[i],
            xerr=e_pred_ci[i], yerr=f1_ci[i],
            fmt="none", ecolor="#222222", elinewidth=1.1, capsize=3, zorder=6,
        )
        dx, dy, ha = offsets_b.get(m, (8, 8, "left"))
        ms_txt = _tr(f"{msize[i]:.3f}") + " MB" if msize[i] < 0.05 else _tr(f"{msize[i]:.2f}") + " MB"
        label_txt = f"{m}\n(" + _tr(f"{e_pred[i]:.3g}") + f" J | {ms_txt} model)"
        ax2.annotate(
            label_txt,
            xy=(e_pred[i], f1_m[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.0,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=st["color"], alpha=0.90),
            zorder=7,
        )

    p_idx_b = _compute_pareto_frontier(e_pred, f1_m)
    ax2.plot(
        e_pred[p_idx_b], f1_m[p_idx_b],
        linestyle="--", color="#444444", linewidth=1.3, alpha=0.8, zorder=3,
        label="Pareto Sınırı (Düşük Enerji, Yüksek F1)",
    )
    ax2.set_xscale("log")
    ax2.set_xlim(0.006, 950)
    ax2.set_ylim(0.610, 0.678)
    ax2.set_title("(b) Tahmin CPU Enerjisi – F1 – Model Boyutu ($n_{\\mathrm{test}}=9.045$)")
    ax2.set_xlabel("Tahmin CPU Enerjisi (J) [log eksen]")
    ax2.set_ylabel("Test F1-Skoru (%100 Eğitim Verisi)")
    ax2.legend(loc="lower left", frameon=True, fontsize=8.0)

    fig.tight_layout()
    _save_fig(fig, figures_dir, "fig4_tradeoff_energy_f1")


def plot_rf_vs_dt_and_power(df: pd.DataFrame, summary_df: pd.DataFrame, figures_dir: Path) -> None:
    """
    Şekil 5:
      Panel (a): Random Forest (T=100, m=sqrt(104)=10) ile tekil Decision Tree (T=1, d=104)
                 arasındaki deneysel maliyet çarpanlarının teorik Big-O oranlarıyla karşılaştırması.
      Panel (b): Tüm koşumlarda (N=100) Süre - CPU Enerjisi doğrusal ilişkisi (E = P_ort * T),
                 Windows CodeCarbon TDP tahmin davranışının deneysel kanıtı.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.7))

    # Panel (a): RF / DT çarpan oranları (%100 veri ve tüm oranlar)
    if {"RF", "DT"}.issubset(set(summary_df["model"].unique())):
        rf = summary_df[summary_df["model"] == "RF"].sort_values("n_train").reset_index(drop=True)
        dt = summary_df[summary_df["model"] == "DT"].sort_values("n_train").reset_index(drop=True)
        x_idx = np.arange(len(rf))
        width = 0.25

        r_fit = rf["fit_time_s_mean"].to_numpy() / dt["fit_time_s_mean"].to_numpy()
        r_pred = rf["pred_time_s_mean"].to_numpy() / dt["pred_time_s_mean"].to_numpy()
        r_size = rf["model_size_mb_mean"].to_numpy() / dt["model_size_mb_mean"].to_numpy()

        b1 = ax1.bar(x_idx - width, r_fit, width, color="#0072B2", label="Eğitim Süresi Oranı (RF / DT)")
        b2 = ax1.bar(x_idx, r_pred, width, color="#E69F00", label="Tahmin Süresi Oranı (RF / DT)")
        b3 = ax1.bar(x_idx + width, r_size, width, color="#CC79A7", label="Model Boyutu Oranı (RF / DT)")

        ax1.axhline(100 * 10 / 104.0, color="#0072B2", linestyle="--", linewidth=1.2,
                    label="Teorik Eğitim Oranı $T\\sqrt{d}/d \\approx 9{,}6\\times$")
        ax1.axhline(100.0, color="#444444", linestyle=":", linewidth=1.2,
                    label="Teorik Tahmin/Bellek Çarpanı $T = 100\\times$")

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax1.annotate(
                    _tr(f"{h:.1f}") + "x",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.3,
                )

        ax1.set_xticks(x_idx)
        ax1.set_xticklabels([f"%{int(round(f*100))}\n({int(n):,})".replace(",", ".") for f, n in zip(rf["fraction"], rf["n_train"])])
        ax1.set_ylim(0, 188)
        ax1.set_title("(a) Random Forest / Decision Tree Maliyet Çarpanları")
        ax1.set_xlabel("Veri Oranı ($n_{\\mathrm{eğitim}}$)")
        ax1.set_ylabel("Deneysel Oran (RF / DT Katı)")
        ax1.legend(loc="upper right", ncol=1, fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92)

    # Panel (b): CodeCarbon Süre vs CPU Enerjisi (fit + pred tüm noktalar)
    all_t = np.concatenate([df["fit_time_s"].to_numpy(), df["pred_time_s"].to_numpy()])
    all_e = np.concatenate([df["fit_cpu_energy_J"].to_numpy(), df["pred_cpu_energy_J"].to_numpy()])
    reg = stats.linregress(np.log10(all_t), np.log10(all_e))
    mean_power = float(np.mean(all_e / all_t))

    for m in summary_df["model"].unique():
        g = df[df["model"] == m]
        st = MODEL_STYLES.get(m, {"color": "#333333", "marker": "o"})
        ax2.scatter(
            g["fit_time_s"], g["fit_cpu_energy_J"],
            color=st["color"], marker=st["marker"], s=34, alpha=0.82,
            label=f"{m} (Eğitim / Tahmin)",
        )
        ax2.scatter(
            g["pred_time_s"], g["pred_cpu_energy_J"],
            color=st["color"], marker=st["marker"], s=34, alpha=0.45, edgecolors=st["color"],
        )

    t_grid = np.logspace(np.log10(all_t.min() * 0.8), np.log10(all_t.max() * 1.2), 100)
    ax2.plot(
        t_grid, mean_power * t_grid,
        color="#222222", linestyle="--", linewidth=1.3,
        label=f"$E = P_{{\\mathrm{{ort}}}} \\cdot T$ ($P_{{\\mathrm{{ort}}}} \\approx {f'{mean_power:.1f}'.replace('.', '{,}')}$ W, $R^2={f'{reg.rvalue**2:.4f}'.replace('.', '{,}')}$)",
    )
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_title("(b) CodeCarbon CPU Enerjisi – Süre İlişkisi ($N=200$ Ölçüm)")
    ax2.set_xlabel("İşlem Süresi $T$ (s) [log eksen]")
    ax2.set_ylabel("CPU Enerjisi $E_{\\mathrm{CPU}}$ (J) [log eksen]")
    ax2.legend(loc="upper left", fontsize=7.5, frameon=True)

    fig.tight_layout()
    _save_fig(fig, figures_dir, "fig5_rf_vs_dt_and_power")


def print_console_digest(summary_df: pd.DataFrame, scaling_df: pd.DataFrame) -> None:
    """Terminale hızlı doğrulama özeti basar."""
    max_frac = float(summary_df["fraction"].max())
    sub = summary_df[summary_df["fraction"] == max_frac]
    print("\n" + "=" * 88)
    print(f"BYM303 ANALİZ ÖZETİ - VERİ ORANI %{int(round(max_frac * 100))} (Ortalama ± Std [±%95 GA])")
    print("=" * 88)
    for _, r in sub.iterrows():
        print(
            f"[{r['model']:>3}] "
            f"Fit: {fmt_mean_std_ci(r, 'fit_time_s', include_bounds=False)} s | "
            f"Pred: {fmt_mean_std_ci(r, 'pred_time_s', include_bounds=False)} s | "
            f"E_fit: {fmt_mean_std_ci(r, 'fit_cpu_energy_J', include_bounds=False)} J | "
            f"E_pred: {fmt_mean_std_ci(r, 'pred_cpu_energy_J', include_bounds=False)} J | "
            f"RAM_fit: {fmt_mean_std_ci(r, 'fit_peak_mb', include_bounds=False)} MB | "
            f"F1: {fmt_mean_std_ci(r, 'f1', is_score=True, include_bounds=False)}"
        )
    print("-" * 88)
    print("Deneysel Log-Log Ölçeklenme Üsleri (alpha):")
    for _, r in scaling_df.iterrows():
        print(
            f"[{r['model']:>3}] "
            f"alpha_fit_t={r['fit_time_s_alpha']:.3f}, "
            f"alpha_pred_t={r['pred_time_s_alpha']:.3f}, "
            f"alpha_fit_E={r['fit_cpu_energy_J_alpha']:.3f}, "
            f"alpha_pred_E={r['pred_cpu_energy_J_alpha']:.3f}, "
            f"alpha_fit_RAM={r['fit_peak_mb_alpha']:.3f}, "
            f"P_fit={r['fit_power_W_mean']:.2f} W, P_pred={r['pred_power_W_mean']:.2f} W"
        )
    print("=" * 88 + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BYM303 Deney Sonuçları İstatistiksel Analiz ve Grafik Üretim Betiği"
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="results_*.csv dosyalarının bulunduğu klasör (varsayılan: results)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis_output"),
        help="Üretilen tablo ve grafiklerin kaydedileceği klasör (varsayılan: analysis_output)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib_ieee()

    df, _ = load_results(args.results_dir)
    summary_df = build_summary_dataframe(df)
    scaling_df = compute_scaling_and_power(df)

    tables_dir = args.output_dir / "tables"
    figures_dir = args.output_dir / "figures"

    export_tables(summary_df, scaling_df, tables_dir)
    plot_scaling_time_and_energy(summary_df, figures_dir)
    plot_scaling_memory_and_f1(summary_df, figures_dir)
    plot_scaling_combined(summary_df, figures_dir)
    plot_scaling_linear_overview(summary_df, figures_dir)
    plot_tradeoff_energy_f1(summary_df, figures_dir)
    plot_rf_vs_dt_and_power(df, summary_df, figures_dir)

    print_console_digest(summary_df, scaling_df)
    print(f"Tablolar kaydedildi : {tables_dir.resolve()}")
    print(f"Grafikler kaydedildi: {figures_dir.resolve()}")


if __name__ == "__main__":
    main()
