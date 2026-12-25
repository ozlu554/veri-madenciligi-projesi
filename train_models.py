"""Ders 4–7: altı regresyon algoritması, CV, hatalar ve ayrı sınıflandırma deneyi.

Çalıştırma: python train_models.py. Önceden ayrılmış test bölmesi korunur.
"""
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
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             median_absolute_error, mean_absolute_percentage_error,
                             classification_report, confusion_matrix, roc_auc_score,
                             roc_curve, f1_score, accuracy_score)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, plot_tree
from dosya_ozeti import ozet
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
            "RMSE": float(np.sqrt(mean_squared_error(y, pred))), "R2": float(r2_score(y, pred)),
            "MedAE": float(median_absolute_error(y, pred)),
            "MAPE": float(mean_absolute_percentage_error(y, pred))}


RAW = {"model__func": [None], "model__inverse_func": [None]}
LOG = {"model__func": [np.log1p], "model__inverse_func": [np.expm1]}


def on_target(estimator):
    """Hedef ölçeği (ham fiyat / log1p) de CV ile seçilebilsin diye sarmalar."""
    return TransformedTargetRegressor(regressor=estimator)


def grid(target, **params):
    return {**target, **{"model__regressor__" + k: v for k, v in params.items()}}


def both(**params):
    return [grid(RAW, **params), grid(LOG, **params)]


def specifications():
    """Altı algoritma + medyan başlangıç. Izgaralar yalnız eğitim CV'sinde aranır."""
    return [
        ("Lineer Regresyon", on_target(LinearRegression()), both()),
        ("kNN Regresyon", on_target(KNeighborsRegressor()),
         both(n_neighbors=[2, 3, 5, 7, 10, 15, 25, 35], weights=["uniform", "distance"], p=[1, 2])),
        ("Regresyon Ağacı", on_target(DecisionTreeRegressor(random_state=SEED)),
         both(max_depth=[3, 5, 6, 8, 10, 12, 15, None], min_samples_leaf=[1, 2, 5, 10, 20, 40])),
        ("Random Forest", on_target(RandomForestRegressor(n_estimators=200, n_jobs=1, random_state=SEED)),
         both(max_depth=[10, 20, None], min_samples_leaf=[1, 2, 4], max_features=[0.1, 0.2, 0.4, 1.0])),
        ("Gradient Boosting", on_target(GradientBoostingRegressor(random_state=SEED, learning_rate=0.1)),
         [grid(RAW, loss=["huber"], n_estimators=[80, 150, 300, 600, 1000], max_depth=[2, 3, 4, 5, 6, 8]),
          grid(LOG, loss=["squared_error"], n_estimators=[80, 150, 300, 600, 1000], max_depth=[2, 3, 4, 5, 6, 8])]),
        # SVR'de C ve epsilon hedefin birimindedir; ham ve log hedefin ızgarası bu yüzden farklıdır.
        ("SVR (RBF)", on_target(SVR(kernel="rbf", cache_size=500)),
         [grid(RAW, C=[1e4, 1e5, 1e6], epsilon=[500, 2000], gamma=[0.01, 0.03, 0.1]),
          grid(LOG, C=[0.3, 1, 3, 10, 30, 100], epsilon=[0.05, 0.1, 0.2], gamma=[0.003, 0.01, 0.03, 0.1])]),
        ("Medyan başlangıç", on_target(DummyRegressor(strategy="median")), [grid(RAW)]),
    ]


def tidy(params):
    """Okunur parametreler: hedef ölçeği ve algoritmanın kendi ayarları."""
    clean = {"hedef": "log1p" if params["model__func"] is not None else "ham"}
    clean.update({k.replace("model__regressor__", ""): v for k, v in params.items() if "regressor__" in k})
    return clean


def cv_table(search):
    """GridSearchCV sonucunu pozitif hatalarla, tek satır = tek ayar olacak şekilde yazar."""
    r = search.cv_results_
    table = pd.DataFrame([tidy(p) for p in r["params"]])
    for m in ["MAE", "RMSE", "MedAE", "MAPE"]:
        table["cv_" + m] = -r["mean_test_" + m]
        table["cv_" + m + "_std"] = r["std_test_" + m]
        table["train_" + m] = -r["mean_train_" + m]
    table["cv_R2"], table["train_R2"] = r["mean_test_R2"], r["mean_train_R2"]
    return table


def at_grid_edge(table, best):
    """Seçilen sayısal ayar, denenen aralığın ucunda mı? (hedef ölçeği içinde)"""
    same = table[table.hedef == best["hedef"]]
    edge = []
    for name, value in best.items():
        if name == "hedef" or isinstance(value, str):
            continue
        tried = same[name].dropna().unique()
        if len(tried) < 3:
            continue
        # None = sınırsız derinlik / doğal üst sınır; max_features için 1.0 doğal sınırdır.
        if value is None or (name == "max_features" and value == 1.0) or (name == "min_samples_leaf" and value == 1):
            continue
        if value in (min(tried), max(tried)) and not (value == max(tried) and same[name].isna().any()):
            edge.append(name)
    return edge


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
    hashes = {p.relative_to(BASE).as_posix(): ozet(p) for p in guarded}
    train, test = load_splits()
    cols = NUMERIC + CATEGORICAL
    X, y = train[cols], train.price
    Xt, yt = test[cols], test.price
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error",
               "R2": "r2", "MedAE": "neg_median_absolute_error",
               "MAPE": "neg_mean_absolute_percentage_error"}
    searches, rows, target_rows, tables = {}, [], [], {}
    for name, model, params in specifications():
        print("CV başlıyor:", name, flush=True)
        search = GridSearchCV(pipe(model), params, scoring=scoring, refit="MAE", cv=cv,
                              n_jobs=-1, return_train_score=True, error_score="raise")
        search.fit(X, y)
        searches[name] = search
        table = tables[name] = cv_table(search)
        table.to_csv(OUT / f"cv_{len(rows) + 1}.csv", index=False)
        best, chosen = tidy(search.best_params_), table.iloc[search.best_index_]
        rows.append({"model": name, "cv_MAE": float(chosen.cv_MAE), "cv_MAE_std": float(chosen.cv_MAE_std),
                     "cv_RMSE": float(chosen.cv_RMSE), "cv_R2": float(chosen.cv_R2),
                     "cv_MedAE": float(chosen.cv_MedAE), "cv_MAPE": float(chosen.cv_MAPE),
                     "cv_train_MAE": float(chosen.train_MAE), "tried_settings": len(table),
                     "cv_table": f"cv_{len(rows) + 1}.csv",
                     "best_params": json.dumps(best, ensure_ascii=False),
                     "grid_edge": ", ".join(at_grid_edge(table, best))})
        for target, part in table.groupby("hedef"):
            top = part.loc[part.cv_MAE.idxmin()]
            target_rows.append({"model": name, "hedef": target, "cv_MAE": float(top.cv_MAE),
                                "cv_MedAE": float(top.cv_MedAE), "cv_RMSE": float(top.cv_RMSE)})
        print(name, "CV MAE:", round(rows[-1]["cv_MAE"], 2), best, "SINIRDA:", rows[-1]["grid_edge"] or "-", flush=True)
    pd.DataFrame(target_rows).to_csv(OUT / "target_transform.csv", index=False)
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
    tables["Regresyon Ağacı"].to_csv(OUT / "tree_complexity.csv", index=False)
    names = tree_search.best_estimator_.named_steps["prepare"].get_feature_names_out()
    fig, ax = plt.subplots(figsize=(16, 7))
    plot_tree(tree_search.best_estimator_.named_steps["model"].regressor_, feature_names=names,
              max_depth=2, filled=True, fontsize=7, ax=ax)
    tree_target = "log(1+fiyat)" if tidy(tree_search.best_params_)["hedef"] == "log1p" else "fiyat"
    ax.set_title(f"Regresyon ağacının ilk 3 seviyesi · eğitim bölümü · value = {tree_target}")
    fig.tight_layout(); fig.savefig(OUT / "regression_tree.png", dpi=130); plt.close(fig)
    pred = best.predict(Xt); residual = yt.to_numpy() - pred
    squared = residual ** 2
    worst = int(np.argmax(squared))
    diagnostics = {"largest_error_source_csv_row": int(test.source_csv_row.iloc[worst]),
        "actual_price": float(yt.iloc[worst]), "predicted_price": float(pred[worst]),
        "squared_error_share": float(squared[worst] / squared.sum()),
        "maximum_training_price": float(y.max())}
    # Şüpheli tek kayıt silinmez; yalnız R² üzerindeki payını göstermek için ayrıca ölçülür.
    keep = np.arange(len(test)) != worst
    effect = []
    for name in scores.model:
        without = metrics(yt[keep], predictions[name].to_numpy()[keep])
        full = scores.set_index("model").loc[name]
        effect.append({"model": name, "MAE_tum": full.test_MAE, "MAE_kayitsiz": without["MAE"],
                       "RMSE_tum": full.test_RMSE, "RMSE_kayitsiz": without["RMSE"],
                       "R2_tum": full.test_R2, "R2_kayitsiz": without["R2"]})
    effect = pd.DataFrame(effect)
    effect.to_csv(OUT / "outlier_effect.csv", index=False)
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
              "outlier_effect": effect.to_dict("records"), "selected_test_metrics": metrics(yt, pred), "test_error_diagnostics": diagnostics,
              "runtime_versions": {p: metadata.version(p) for p in ["numpy","pandas","scikit-learn","scipy","joblib"]}}
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    score_text = scores[["model", "cv_MAE", "cv_MAE_std", "test_MAE", "test_MedAE", "test_MAPE", "test_RMSE", "test_R2"]].round(3).to_string(index=False)
    settings = [f"- {r.model}: `{r.best_params}` ({r.tried_settings} ayar denendi)" for r in scores.itertuples()]
    second = scores.iloc[1]
    best_test = scores.loc[scores.test_MAE.idxmin()]
    lines = ["# Algoritma ve Performans Karşılaştırması", "",
        "## Problem ve yöntem", "Hedef araç fiyatıdır. Altı algoritma (lineer regresyon, kNN, regresyon ağacı, Random Forest, Gradient Boosting, SVR) ve medyan başlangıç yöntemi karşılaştırıldı.",
        "Önceden ayrılmış 3.207 eğitim / 802 test kaydı aynen korundu. Eğitimde 5 katlı KFold (shuffle=True, seed=42) uygulandı.",
        "Her CV katında doldurma/kodlama/ölçekleme yeniden yalnızca o katın eğitiminde öğrenildi. Hazır X_train matrisiyle CV yapılmadı.",
        "Her algoritmada hedef ölçeği de (ham fiyat veya log1p) bir ayar olarak denendi; tahminler özgün fiyat birimine geri çevrilip ölçüldü. Karşılaştırma target_transform.csv içindedir.",
        "Parametre aralıkları kodda sabittir. En iyi ayar aralığın ucunda çıktığında aralık yalnız CV sonucuna bakılarak genişletildi; grid_edge sütunu uçta kalan ayar olup olmadığını gösterir. Model/parametre seçimi ortalama doğrulama MAE'sine göre yapıldı. Test sonuçları ancak seçim dondurulduktan sonra üretildi; modellerin test sıralaması seçim amacıyla kullanılmadı.",
        "", "## Sonuçlar", "```text", score_text, "```", "Seçilen ayarlar:", *settings, "",
        f"**Seçilen yöntem: {winner}.** Seçim CV MAE'sine dayanır; bu veri/bölme/ızgara dışındaki üstünlüğü kanıtlamaz. İkinci sıradaki {second.model} ile CV MAE farkı {second.cv_MAE - scores.iloc[0].cv_MAE:.2f}; katlar arası standart sapma {scores.iloc[0].cv_MAE_std:.2f} olduğundan fark küçük sayılmalıdır. Testte en düşük MAE: {best_test.model} ({best_test.test_MAE:.2f}); seçim buna göre değiştirilmedi.",
        "MAE ortalama mutlak hata, RMSE büyük hatalara daha duyarlı karekök hata; ikisi hedefin fiyat birimindedir. R² yüzde doğruluk değildir ve negatif olabilir. MedAE (medyan mutlak hata) tek bir uç kayıttan etkilenmez; MAPE fiyatın oranı cinsinden ortalama hatadır (0,21 = %21).",
        "CV standart sapması katlar arasındaki değişimi gösterir, güven aralığı değildir. Aynı CV'de çok sayıda aday arasından seçilen skor iyimser olabilir; sabit test nihai değerlendirmedir.",
        f"En büyük karesel hata kaynak CSV satırı {diagnostics['largest_error_source_csv_row']}: gerçek fiyat {diagnostics['actual_price']:.2f}, tahmin {diagnostics['predicted_price']:.2f}. Bu kayıt toplam test karesel hatasının %{100*diagnostics['squared_error_share']:.2f}'sini oluşturur; eğitimdeki en büyük fiyat {diagnostics['maximum_training_price']:.2f}. Kayıt silinmedi, model buna bakılarak yeniden ayarlanmadı.",
        "", "## Tek kaydın etkisi",
        f"Asıl sonuç yukarıdaki tüm test tablosudur. Aşağıda aynı tahminler, {diagnostics['largest_error_source_csv_row']}. satırdaki kayıt ölçüm dışı bırakılarak yeniden puanlandı; model yeniden eğitilmedi ve seçim değişmedi. Bu fiyat aynı marka/model için olağandışı olduğundan hatalı giriş olabilir, fakat dış kaynakla doğrulanmadı.",
        "```text", effect.round(3).to_string(index=False), "```",
        "", "## Eğitim–doğrulama farkı ve yorumlama", "Ağaçların eğitim/doğrulama skorları ve derinlik/yaprak parametreleri tree_complexity.csv içindedir; ilk seviyeleri regression_tree.png gösterir.",
        "Ağaçtaki eşikler ön işlenmiş/standartlaştırılmış özelliklere aittir; ham mil/fiyat birimi gibi okunmamalıdır. Bu bir regresyon ağacıdır: Gini/entropi değil hata azalması kullanır.",
        "Negatif lineer fiyat tahminleri kırpılmadı; sayıları karşılaştırma CSV'sinde raporlanır. Uç fiyatlar silinmedi. Log hedefle eğitilen ağaçta yaprak değerleri log(1+fiyat) birimindedir.",
        "", "## Ayrı sınıflandırma deneyi", classification["description"],
        "Karar ağacı, kNN ve Gaussian Naive Bayes; çoğunluk başlangıç yöntemiyle karşılaştırıldı. Seçim eğitimde 5 katlı StratifiedKFold macro-F1 ile yapıldı.",
        "Fiyat, fiyat grubu ve kayıt numarası girdilere alınmadı. Her katın ön işlemesi kendi eğitiminde öğrenildi. GaussianNB için sayısal/one-hot girdiler kullanıldı; normal dağılım ve koşullu bağımsızlık varsayımları tam karşılanmayabilir.",
        "Karışıklık matrisi, accuracy, macro-F1, sınıf bazlı precision/recall/F1 ve ROC-AUC classification_results.json içindedir. Yeniden örnekleme yapılmadı; sınıf sayıları raporlandı.",
        "", "## Kaynaklar ve sınırlar", "Ders 4: karar ağacı/budama/çapraz doğrulama; Ders 5: kNN ve Naive Bayes; Ders 6: regresyon, MAE/RMSE/R² ve artıklar; Ders 7: topluluk yöntemleri ve sınıflandırma ölçütleri. Random Forest ve Gradient Boosting'in regresyon sürümleri fiyat hedefine uyarlanmıştır.",
        "Veri toplama tarihi/araç kimliği bilinmediği için zaman veya aynı araç gruplarına göre ayrım doğrulanamaz. Kayıtların bağımsızlığı ve piyasa temsiliyeti garanti edilmez. Tahminler ticari ekspertiz değildir.",
        "Önceki EDA tüm veri üzerinde yapılmıştı; test böylece bütünüyle görülmemiş bir araştırma seti değildir. Beş algoritmalı ilk sürümün test sonuçları görüldükten sonra SVR, log hedef ve geniş aralıklar eklendi; bu ayarların seçimi yalnız eğitim CV ile yapıldı, ancak test seti artık tamamen el değmemiş sayılmaz. Daha güçlü genelleme kanıtı için yeni bağımsız veri gerekir.",
        "Kaynak CSV'ler değiştirilmedi. Modeller data/models, karşılaştırmalar reports/models altında. Tekrar çalıştırma bu yeni çıktıları yeniden üretir.", ""]
    (OUT / "MODEL_RAPORU.md").write_text("\n".join(lines), encoding="utf-8")
    for relative, expected in hashes.items():
        assert ozet(BASE / relative) == expected
    print("Seçilen:", winner, result["selected_test_metrics"], flush=True)


def classification_experiment(train, test):
    # Etiket sınırı özelliklerden öğrenilmez; sadece eğitim hedef medyanı sabitlenir.
    threshold = float(train.price.median())
    y, yt = (train.price >= threshold).astype(int), (test.price >= threshold).astype(int)
    cols = NUMERIC + CATEGORICAL
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    candidates = [
        ("Karar Ağacı", DecisionTreeClassifier(random_state=SEED), {"model__max_depth": [3, 5, 6, 8, 10, 12, None], "model__min_samples_leaf": [2, 5, 10, 20, 40]}),
        ("kNN", KNeighborsClassifier(), {"model__n_neighbors": [3, 5, 10, 15, 25, 35, 50, 75, 100], "model__weights": ["uniform", "distance"], "model__p": [1, 2]}),
        ("Gaussian Naive Bayes", GaussianNB(), {"model__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]}),
        ("Çoğunluk başlangıç", DummyClassifier(strategy="most_frequent"), {}),
    ]
    fitted = []
    for name, estimator, params in candidates:
        search = GridSearchCV(pipe(estimator), params, scoring="f1_macro", cv=cv, n_jobs=-1, error_score="raise")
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
