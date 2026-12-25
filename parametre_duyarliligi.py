"""Ek analiz: hiperparametre duyarlılığı ve hedef dönüşümünün etkisi.

train_models.py'nin kaydettiği eğitim CV tablolarını okur; model eğitmez ve
test verisine bakmaz. Her grafikte tek parametre değişir, diğerleri seçilen
değerde sabit kalır.
"""
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(BASE / ".matplotlib-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = BASE / "reports" / "models"
OUT = BASE / "reports" / "sensitivity"
SWEEPS = [
    ("kNN Regresyon", "n_neighbors", "Komşu sayısı (k)", False),
    ("Regresyon Ağacı", "max_depth", "En büyük derinlik", False),
    ("Random Forest", "min_samples_leaf", "Yapraktaki en az kayıt", False),
    ("Gradient Boosting", "n_estimators", "Ağaç sayısı", False),
    ("Gradient Boosting", "max_depth", "Ağaç derinliği", False),
    ("SVR (RBF)", "C", "C (ceza katsayısı, log eksen)", True),
]


def sweep(table, best, name):
    """Diğer ayarlar seçilen değerdeyken `name` parametresinin satırları."""
    keep = pd.Series(True, index=table.index)
    for key, value in best.items():
        if key != name:
            keep &= table[key].isna() if value is None else table[key] == value
    return table[keep].sort_values(name, na_position="last")


def number(value):
    return f"{value:,.0f}".replace(",", ".")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(MODELS / "regression_comparison.csv").set_index("model")
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    rows, notes = [], []
    for ax, (model, name, label, log) in zip(axes.flat, SWEEPS):
        best = json.loads(scores.loc[model, "best_params"])
        part = sweep(pd.read_csv(MODELS / scores.loc[model, "cv_table"]), best, name)
        ticks = ["sınırsız" if pd.isna(v) else f"{v:g}" for v in part[name]]
        x = part[name].to_numpy(float) if log else np.arange(len(part))
        ax.errorbar(x, part.cv_MAE, yerr=part.cv_MAE_std, marker="o", capsize=3, label="Doğrulama (5 kat, ± std)")
        ax.plot(x, part.train_MAE, marker="s", linestyle="--", label="Eğitim")
        if log:
            ax.set_xscale("log")
        else:
            ax.set_xticks(x, ticks)
        chosen = part[name].isna() if best[name] is None else part[name] == best[name]
        ax.axvline(x[np.flatnonzero(chosen)[0]], color="gray", linewidth=1, linestyle=":", label="Seçilen")
        ax.set(title=f"{model} · {label.split(' (')[0]}", xlabel=label, ylabel="MAE ($)")
        ax.set_ylim(bottom=0); ax.grid(alpha=.3); ax.legend(fontsize=8)
        for tick, (_, r) in zip(ticks, part.iterrows()):
            rows.append({"model": model, "parametre": name, "deger": tick, "cv_MAE": r.cv_MAE,
                         "cv_MAE_std": r.cv_MAE_std, "train_MAE": r.train_MAE})
        low, high = part.loc[part.cv_MAE.idxmin()], part.loc[part.cv_MAE.idxmax()]
        show = lambda r: "sınırsız" if pd.isna(r[name]) else f"{r[name]:g}"
        notes.append(f"- **{model}, `{name}`:** en düşük CV MAE {number(low.cv_MAE)} ({show(low)}), "
                     f"en yüksek {number(high.cv_MAE)} ({show(high)}); fark {number(high.cv_MAE - low.cv_MAE)}. "
                     f"Seçilen ayarda eğitim MAE {number(part[chosen.to_numpy()].train_MAE.iloc[0])}.")
    fig.suptitle("Hiperparametre duyarlılığı · yalnız eğitim verisinde 5 katlı doğrulama")
    fig.tight_layout(); fig.savefig(OUT / "parameter_sensitivity.png", dpi=130); plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / "parameter_sensitivity.csv", index=False)

    target = pd.read_csv(MODELS / "target_transform.csv")
    wide = target[target.model != "Medyan başlangıç"].pivot(index="model", columns="hedef", values="cv_MAE")
    wide = wide.loc[[m for m in scores.index if m in wide.index]]
    wide["log_kazanci"] = wide.ham - wide.log1p
    wide.to_csv(OUT / "target_transform.csv")
    fig, ax = plt.subplots(figsize=(11, 5))
    y = np.arange(len(wide))
    ax.barh(y - .2, wide.ham, height=.38, label="Ham fiyat hedefi")
    ax.barh(y + .2, wide.log1p, height=.38, label="log(1 + fiyat) hedefi")
    ax.set_yticks(y, wide.index); ax.invert_yaxis(); ax.legend()
    ax.set(title="Hedef dönüşümünün etkisi · her durumda o hedefin en iyi ayarı", xlabel="5 katlı doğrulama MAE ($)", ylabel="Algoritma")
    fig.tight_layout(); fig.savefig(OUT / "target_transform.png", dpi=140); plt.close(fig)

    lines = ["# Parametre Duyarlılığı ve Hedef Dönüşümü", "",
             "Yalnız eğitim verisindeki 5 katlı doğrulama sonuçları kullanıldı; test verisi okunmadı. Her satırda tek parametre değişir, diğerleri seçilen değerde sabittir.",
             "", "## Parametrelerin etkisi", *notes, "",
             "Eğitim hatası düşerken doğrulama hatası düşmüyorsa ek karmaşıklık genellemeye yaramıyor demektir (aşırı öğrenme). Uzaklık ağırlıklı kNN'de eğitim hatasının sıfıra yakın olması beklenir: her kayıt kendi en yakın komşusudur.",
             "", "## Hedefi log(1 + fiyat) yapmak", "```text", wide.round(0).to_string(), "```",
             "`log_kazanci` pozitifse log hedef o algoritmada doğrulama MAE'sini düşürmüştür. Her algoritma için hedef ölçeği de bir ayar olarak CV ile seçildi.", ""]
    (OUT / "DUYARLILIK_RAPORU.md").write_text("\n".join(lines), encoding="utf-8")
    print("Duyarlılık analizi hazır; test verisi kullanılmadı.")


if __name__ == "__main__":
    main()
