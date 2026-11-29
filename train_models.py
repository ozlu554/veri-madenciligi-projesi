"""Ders 4–7: beş regresyon ailesi, CV, hatalar ve ayrı sınıflandırma deneyi.

Çalıştırma: python train_models.py. Önceden ayrılmış test bölmesi korunur.
"""
import hashlib
import json
import os
from importlib import metadata
from pathlib import Path

BASE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(BASE / ".matplotlib-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             classification_report, confusion_matrix, roc_auc_score,
                             roc_curve, f1_score, accuracy_score)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, plot_tree
from prepare_regression import make_preprocessor, NUMERIC, CATEGORICAL

OUT = BASE / "reports" / "models"
ART = BASE / "data" / "models"
SEED = 42


def pipe(model):
    # Yoğun çıktı GaussianNB/GradientBoosting ile uyumlu; 79 sütunda küçük.
    # Ön işleyici yalnız sklearn sınıfları içerir, başka süreçte yüklenebilir.
    return Pipeline([("prepare", make_preprocessor().set_params(sparse_threshold=0.0)),
                     ("model", model)])


def metrics(y, pred):
    return {"MAE": float(mean_absolute_error(y, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y, pred))), "R2": float(r2_score(y, pred))}


def load_splits():
    train = pd.read_csv(BASE / "data/regression/train_before_preprocessing.csv")
    test = pd.read_csv(BASE / "data/regression/test_before_preprocessing.csv")
    assert set(train.source_csv_row).isdisjoint(test.source_csv_row)
    return train, test


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    guarded = [BASE / "used_cars.csv", BASE / "data/used_cars_features.csv",
               BASE / "data/regression/train_before_preprocessing.csv",
               BASE / "data/regression/test_before_preprocessing.csv"]
    hashes = {str(p.relative_to(BASE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in guarded}
    train, test = load_splits()
    cols = NUMERIC + CATEGORICAL
    X, y = train[cols], train.price
    Xt, yt = test[cols], test.price
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    specifications = [
        ("Lineer Regresyon", LinearRegression(), {}),
        ("kNN Regresyon", KNeighborsRegressor(n_jobs=1),
         {"model__n_neighbors": [5, 15, 35], "model__weights": ["uniform", "distance"]}),
        ("Regresyon Ağacı", DecisionTreeRegressor(random_state=SEED),
         {"model__max_depth": [3, 6, 10, None], "model__min_samples_leaf": [5, 20]}),
        ("Random Forest", RandomForestRegressor(n_estimators=100, n_jobs=1, random_state=SEED),
         {"model__max_depth": [10, None], "model__min_samples_leaf": [2, 8]}),
        ("Gradient Boosting", GradientBoostingRegressor(random_state=SEED),
         {"model__n_estimators": [80, 150], "model__max_depth": [2, 3], "model__loss": ["huber"]}),
    ]
    # Baseline ve log-hedef deneyi de aynı katlarla ölçülür; toplam 5 algoritma ailesi.
    specifications += [
        ("Medyan başlangıç", DummyRegressor(strategy="median"), {}),
        ("Lineer Regresyon (log hedef)", TransformedTargetRegressor(
            regressor=LinearRegression(), func=np.log1p, inverse_func=np.expm1), {}),
    ]
    searches, rows = {}, []
    for name, model, params in specifications:
        print("CV başlıyor:", name, flush=True)
        search = GridSearchCV(pipe(model), params, scoring={"MAE": "neg_mean_absolute_error",
            "RMSE": "neg_root_mean_squared_error", "R2": "r2"}, refit="MAE", cv=cv,
            n_jobs=1, return_train_score=True, error_score="raise")
        search.fit(X, y)
        searches[name] = search
        r, i = search.cv_results_, search.best_index_
        rows.append({"model": name, "cv_MAE": -float(r["mean_test_MAE"][i]),
                     "cv_MAE_std": float(r["std_test_MAE"][i]),
                     "cv_RMSE": -float(r["mean_test_RMSE"][i]),
                     "cv_R2": float(r["mean_test_R2"][i]),
                     "cv_train_MAE": -float(r["mean_train_MAE"][i]),
                     "best_params": json.dumps(search.best_params_, ensure_ascii=False)})
        pd.DataFrame(r).to_csv(OUT / f"cv_{len(rows)}.csv", index=False)
        print(name, "CV MAE:", round(rows[-1]["cv_MAE"], 2), flush=True)
    # Seçim bu noktada dondurulur; test hatası kazananı değiştirmez.
    winner = min(rows, key=lambda r: r["cv_MAE"])["model"]
    predictions = pd.DataFrame({"source_csv_row": test.source_csv_row, "actual_price": yt})
    for row in rows:
        pred = searches[row["model"]].predict(Xt)
        if not np.isfinite(pred).all():
            raise ValueError("Sonlu olmayan tahmin.")
        row.update({"test_" + k: v for k, v in metrics(yt, pred).items()})
        row["negative_test_predictions"] = int((pred < 0).sum())
        predictions[row["model"]] = pred
    scores = pd.DataFrame(rows).sort_values("cv_MAE")
    scores.to_csv(OUT / "regression_comparison.csv", index=False)
    predictions.to_csv(OUT / "test_predictions.csv", index=False)
    best = searches[winner].best_estimator_
    joblib.dump(best, ART / "best_price_model.joblib")
    np.testing.assert_allclose(joblib.load(ART / "best_price_model.joblib").predict(Xt), best.predict(Xt))

    # Önceden belirlenen derinliklerin eğitim/doğrulama farkı, testte ayar aranmadan.
    tree_search = searches["Regresyon Ağacı"]
    depth_scores = pd.DataFrame(tree_search.cv_results_)
    depth_scores.to_csv(OUT / "tree_complexity.csv", index=False)
    names = tree_search.best_estimator_.named_steps["prepare"].get_feature_names_out()
    fig, ax = plt.subplots(figsize=(16, 7))
    plot_tree(tree_search.best_estimator_.named_steps["model"], feature_names=names,
              max_depth=2, filled=True, fontsize=7, ax=ax)
    ax.set_title("Regresyon ağacının ilk 3 seviyesi · eğitim bölümü")
    fig.tight_layout(); fig.savefig(OUT / "regression_tree.png", dpi=130); plt.close(fig)
    pred = best.predict(Xt); residual = yt.to_numpy() - pred
    squared = residual ** 2
    worst = int(np.argmax(squared))
    diagnostics = {"largest_error_source_csv_row": int(test.source_csv_row.iloc[worst]),
        "actual_price": float(yt.iloc[worst]), "predicted_price": float(pred[worst]),
        "squared_error_share": float(squared[worst] / squared.sum()),
        "maximum_training_price": float(y.max())}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].scatter(yt, pred, s=9, alpha=.5)
    lo, hi = min(yt.min(), pred.min()), max(yt.max(), pred.max())
    axes[0].plot([lo, hi], [lo, hi], color="black", linewidth=1)
    axes[0].set(title="Gerçek ve tahmin edilen fiyat", xlabel="Gerçek fiyat ($ gösterimi)", ylabel="Tahmin ($ gösterimi)")
    axes[1].scatter(pred, residual, s=9, alpha=.5); axes[1].axhline(0, color="black")
    axes[1].set(title="Artık analizi", xlabel="Tahmin ($ gösterimi)", ylabel="Gerçek − tahmin ($)")
    axes[2].hist(residual, bins=35)
    axes[2].set(title="Hata dağılımı", xlabel="Gerçek − tahmin ($)", ylabel="Test kaydı sayısı")
    fig.suptitle(winner + " · sabit test bölümü (802 araç)")
    fig.tight_layout(); fig.savefig(OUT / "prediction_diagnostics.png", dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.barh(scores.model, scores.cv_MAE, xerr=scores.cv_MAE_std)
    ax.invert_yaxis(); ax.set(title="5 katlı doğrulama fiyat hatası (düşük daha iyi)",
                            xlabel="Ortalama MAE ± katlar arası standart sapma ($)", ylabel="Yöntem")
    fig.tight_layout(); fig.savefig(OUT / "model_comparison.png", dpi=140); plt.close(fig)

    classification = classification_experiment(train, test)
    result = {"selection_metric": "5-fold CV MAE (training only)", "selected_model": winner,
              "train_rows": len(train), "test_rows": len(test), "scores": scores.to_dict("records"),
              "source_sha256": hashes, "classification": classification,
              "selected_test_metrics": metrics(yt, pred), "test_error_diagnostics": diagnostics,
              "runtime_versions": {p: metadata.version(p) for p in ["numpy","pandas","scikit-learn","scipy","joblib"]}}
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    score_text = scores[["model", "cv_MAE", "cv_MAE_std", "test_MAE", "test_RMSE", "test_R2"]].round(3).to_string(index=False)
    lines = ["# Algoritma ve Performans Karşılaştırması", "",
        "## Problem ve yöntem", "Hedef araç fiyatıdır. Beş regresyon ailesi ve medyan başlangıç yöntemi karşılaştırıldı. Lineer modelin log1p hedefli sürümü ek bir dönüşüm deneyidir.",
        "Önceden ayrılmış 3.207 eğitim / 802 test kaydı aynen korundu. Eğitimde 5 katlı KFold (shuffle=True, seed=42) uygulandı.",
        "Her CV katında doldurma/kodlama/ölçekleme yeniden yalnızca o katın eğitiminde öğrenildi. Hazır X_train matrisiyle CV yapılmadı.",
        "Parametre ızgaraları kodda sabittir. Model/parametre seçimi ortalama doğrulama MAE'sine göre yapıldı. Test sonuçları ancak seçim dondurulduktan sonra üretildi; modellerin test sıralaması seçim amacıyla kullanılmadı.",
        "", "## Sonuçlar", "```text", score_text, "```",
        f"**Seçilen yöntem: {winner}.** Seçim CV MAE'sine dayanır; bu veri/bölme/ızgara dışındaki üstünlüğü kanıtlamaz.",
        "MAE ortalama mutlak hata, RMSE büyük hatalara daha duyarlı karekök hata; ikisi hedefin fiyat birimindedir. R² yüzde doğruluk değildir ve negatif olabilir.",
        "CV standart sapması katlar arasındaki değişimi gösterir, güven aralığı değildir. Aynı CV'de çok sayıda aday arasından seçilen skor iyimser olabilir; sabit test nihai değerlendirmedir.",
        f"En büyük karesel hata kaynak CSV satırı {diagnostics['largest_error_source_csv_row']}: gerçek fiyat {diagnostics['actual_price']:.2f}, tahmin {diagnostics['predicted_price']:.2f}. Bu kayıt toplam test karesel hatasının %{100*diagnostics['squared_error_share']:.2f}'sini oluşturur; eğitimdeki en büyük fiyat {diagnostics['maximum_training_price']:.2f}. Kayıt silinmedi, model buna bakılarak yeniden ayarlanmadı.",
        "", "## Eğitim–doğrulama farkı ve yorumlama", "Ağaçların eğitim/doğrulama skorları ve derinlik/yaprak parametreleri tree_complexity.csv içindedir; ilk seviyeleri regression_tree.png gösterir.",
        "Ağaçtaki eşikler ön işlenmiş/standartlaştırılmış özelliklere aittir; ham mil/fiyat birimi gibi okunmamalıdır. Bu bir regresyon ağacıdır: Gini/entropi değil hata azalması kullanır.",
        "Negatif lineer fiyat tahminleri kırpılmadı; sayıları karşılaştırma CSV'sinde raporlanır. Uç fiyatlar silinmedi. Log-hedef modelinin skorları tekrar özgün fiyat ölçeğinde hesaplandı; dönüşümün daha iyi olacağı varsayılmadı.",
        "", "## Ayrı sınıflandırma deneyi", classification["description"],
        "Karar ağacı, kNN ve Gaussian Naive Bayes; çoğunluk başlangıç yöntemiyle karşılaştırıldı. Seçim eğitimde 5 katlı StratifiedKFold macro-F1 ile yapıldı.",
        "Fiyat, fiyat grubu ve kayıt numarası girdilere alınmadı. Her katın ön işlemesi kendi eğitiminde öğrenildi. GaussianNB için sayısal/one-hot girdiler kullanıldı; normal dağılım ve koşullu bağımsızlık varsayımları tam karşılanmayabilir.",
        "Karışıklık matrisi, accuracy, macro-F1, sınıf bazlı precision/recall/F1 ve ROC-AUC classification_results.json içindedir. Yeniden örnekleme yapılmadı; sınıf sayıları raporlandı.",
        "", "## Kaynaklar ve sınırlar", "Ders 4: karar ağacı/budama/çapraz doğrulama; Ders 5: kNN ve Naive Bayes; Ders 6: regresyon, MAE/RMSE/R² ve artıklar; Ders 7: topluluk yöntemleri ve sınıflandırma ölçütleri. Random Forest ve Gradient Boosting'in regresyon sürümleri fiyat hedefine uyarlanmıştır.",
        "Veri toplama tarihi/araç kimliği bilinmediği için zaman veya aynı araç gruplarına göre ayrım doğrulanamaz. Kayıtların bağımsızlığı ve piyasa temsiliyeti garanti edilmez. Tahminler ticari ekspertiz değildir.",
        "Önceki EDA tüm veri üzerinde yapılmıştı; test böylece bütünüyle görülmemiş bir araştırma seti değildir. Yeni ayarlar test sonuçlarına göre değiştirilmedi. Daha güçlü genelleme kanıtı için yeni bağımsız veri gerekir.",
        "Kaynak CSV'ler değiştirilmedi. Modeller data/models, karşılaştırmalar reports/models altında. Tekrar çalıştırma bu yeni çıktıları yeniden üretir.", ""]
    (OUT / "MODEL_RAPORU.md").write_text("\n".join(lines), encoding="utf-8")
    for relative, expected in hashes.items():
        assert hashlib.sha256((BASE / relative).read_bytes()).hexdigest() == expected
    print("Seçilen:", winner, result["selected_test_metrics"], flush=True)


def classification_experiment(train, test):
    # Etiket sınırı özelliklerden öğrenilmez; sadece eğitim hedef medyanı sabitlenir.
    threshold = float(train.price.median())
    y, yt = (train.price >= threshold).astype(int), (test.price >= threshold).astype(int)
    cols = NUMERIC + CATEGORICAL
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    candidates = [
        ("Karar Ağacı", DecisionTreeClassifier(random_state=SEED), {"model__max_depth": [3, 6], "model__min_samples_leaf": [10]}),
        ("kNN", KNeighborsClassifier(), {"model__n_neighbors": [5, 15, 35]}),
        ("Gaussian Naive Bayes", GaussianNB(), {"model__var_smoothing": [1e-9, 1e-6]}),
        ("Çoğunluk başlangıç", DummyClassifier(strategy="most_frequent"), {}),
    ]
    fitted = []
    for name, estimator, params in candidates:
        search = GridSearchCV(pipe(estimator), params, scoring="f1_macro", cv=cv, n_jobs=1, error_score="raise")
        search.fit(train[cols], y)
        fitted.append((name, search))
    selected = max(fitted, key=lambda item: item[1].best_score_)[0]
    results = []
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, search in fitted:
        pred = search.predict(test[cols]); prob = search.predict_proba(test[cols])[:, 1]
        results.append({"model": name, "cv_macro_F1": float(search.best_score_),
            "test_accuracy": float(accuracy_score(yt, pred)), "test_macro_F1": float(f1_score(yt, pred, average="macro")),
            "test_ROC_AUC": float(roc_auc_score(yt, prob)), "confusion_matrix": confusion_matrix(yt, pred).tolist(),
            "classification_report": classification_report(yt, pred, output_dict=True, zero_division=0),
            "best_params": search.best_params_})
        fpr, tpr, _ = roc_curve(yt, prob); ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], "k--"); ax.legend(fontsize=8)
    ax.set(title="Fiyat grubu sınıflandırması · sabit test bölümü", xlabel="Yanlış pozitif oranı", ylabel="Doğru pozitif oranı")
    fig.tight_layout(); fig.savefig(OUT / "classification_roc.png", dpi=140); plt.close(fig)
    desc = f"Eğitim fiyat medyanı {threshold:.2f} eşik alındı: 0=eşiğin altı, 1=eşiğe eşit/üstü. Bu yapay bir ders etiketi, gerçek ucuz/pahalı veya lüks araç sınıfı değildir."
    output = {"description": desc, "threshold": threshold, "selected_by_cv": selected,
              "train_class_counts": {str(k): int(v) for k, v in y.value_counts().items()},
              "test_class_counts": {str(k): int(v) for k, v in yt.value_counts().items()}, "scores": results}
    (OUT / "classification_results.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


if __name__ == "__main__":
    main()
