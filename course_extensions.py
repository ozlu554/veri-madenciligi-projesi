"""Ders 2–3: sözlük, ölçekler, ayrıklaştırma, benzerlik, PCA ve özellik ilişkisi."""
import hashlib
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(BASE / ".matplotlib-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.metrics import pairwise_distances
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler, KBinsDiscretizer
from prepare_clustering import FEATURES

OUT = BASE / "reports/course"
ART = BASE / "data/course"
DICTIONARY = [
    ("brand", "Marka", "nominal", "kategori"), ("model", "Model", "nominal", "kategori"),
    ("model_year", "Model yılı", "aralık", "yıl"), ("milage", "Kat edilen mesafe", "oran", "mil"),
    ("fuel_type", "Yakıt türü", "nominal", "kategori"), ("engine", "Ham motor açıklaması", "metin", "karma"),
    ("transmission", "Ham şanzıman açıklaması", "metin", "kategori"),
    ("ext_col", "Dış renk", "nominal", "kategori"), ("int_col", "İç renk", "nominal", "kategori"),
    ("accident", "Bildirilen kaza/hasar bilgisi", "nominal", "kategori; eksik bilinmiyor"),
    ("clean_title", "Temiz tescil beyanı", "nominal", "Yes veya eksik; eksik No değildir"),
    ("price", "İlan fiyatı", "oran", "$ gösterimi; para birimi kodu doğrulanmadı"),
    ("horsepower_hp", "Motor gücü", "oran", "HP"),
    ("engine_displacement_l", "Motor hacmi", "oran", "litre"),
    ("cylinder_count", "Silindir sayısı", "oran/ayrık", "adet"),
    ("transmission_group", "Şanzıman grubu", "nominal", "kategori"),
    ("accident_missing", "Kaza bilgisi eksikliği", "ikili nominal", "0/1"),
    ("clean_title_missing", "Tescil bilgisi eksikliği", "ikili nominal", "0/1"),
]


def similar_vehicles(index=0, count=5):
    """Fiyat kullanmadan teknik benzerlik; aynı satırı listeden çıkarır."""
    data = pd.read_csv(BASE / "data/used_cars_features.csv")
    matrix = np.load(BASE / "data/clustering/X_clustering.npy")
    if not 0 <= index < len(data):
        raise ValueError("Araç indeksi veri sınırları içinde olmalı.")
    rows = []
    for metric in ["euclidean", "manhattan"]:
        distances = pairwise_distances(matrix[index:index+1], matrix, metric=metric)[0]
        order = np.argsort(distances, kind="stable")
        for rank, j in enumerate([j for j in order if j != index][:count], 1):
            row = data.iloc[j]
            rows.append({"metric": metric, "rank": rank, "source_csv_row": int(j + 2),
                         "brand": row.brand, "model": row.model, "model_year": int(row.model_year),
                         "distance": float(distances[j]), "price_context_only": float(row.price),
                         "imputed_fields": int(row[FEATURES].isna().sum())})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True); ART.mkdir(parents=True, exist_ok=True)
    path = BASE / "data/used_cars_features.csv"
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    data = pd.read_csv(path)
    pd.DataFrame(DICTIONARY, columns=["column", "meaning", "measurement_scale", "unit_or_note"]).to_csv(OUT / "data_dictionary.csv", index=False)
    X = data[FEATURES]
    filled = SimpleImputer(strategy="median").fit_transform(X)
    summary, scaled = [], {}
    for name, scaler in [("Min-Max", MinMaxScaler()), ("Standard", StandardScaler()), ("Robust", RobustScaler())]:
        values = scaler.fit_transform(filled)
        assert np.isfinite(values).all()
        scaled[name] = values
        for j, col in enumerate(FEATURES):
            summary.append({"method": name, "column": col, "min": float(values[:,j].min()),
                            "max": float(values[:,j].max()), "median": float(np.median(values[:,j])),
                            "std": float(values[:,j].std()),
                            "IQR": float(np.percentile(values[:,j],75)-np.percentile(values[:,j],25))})
    pd.DataFrame(summary).to_csv(OUT / "scaling_comparison.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (name, values) in zip(axes, scaled.items()):
        ax.hist(values[:,FEATURES.index("milage")], bins=35)
        ax.set(title=name, xlabel="Ölçeklenmiş mesafe (birimsiz)", ylabel="Araç sayısı")
    fig.suptitle("Ölçekleme karşılaştırması · tüm 4.009 araç · mesafe")
    fig.tight_layout(); fig.savefig(OUT / "scalers.png", dpi=140); plt.close(fig)

    # Tam veriyle yalnızca keşifsel aralık karşılaştırması; modele beslenmez.
    bins = []
    for strategy in ["uniform", "quantile"]:
        encoder = KBinsDiscretizer(n_bins=4, encode="ordinal", strategy=strategy, subsample=None)
        ids = encoder.fit_transform(data[["milage"]]).ravel().astype(int)
        edges = encoder.bin_edges_[0]
        for i in range(len(edges)-1):
            bins.append({"method": strategy, "bin": i+1, "left_miles": float(edges[i]),
                         "right_miles": float(edges[i+1]), "count": int((ids==i).sum()),
                         "right_inclusive": i == len(edges)-2})
    pd.DataFrame(bins).to_csv(OUT / "discretization.csv", index=False)

    pca_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler", StandardScaler()), ("pca", PCA(n_components=2, random_state=42))])
    points = pca_pipe.fit_transform(X)
    assert points.shape == (len(data),2) and np.isfinite(points).all()
    variance = pca_pipe.named_steps["pca"].explained_variance_ratio_
    pd.DataFrame({"source_csv_row": data.index+2, "PC1": points[:,0], "PC2": points[:,1]}).to_csv(ART / "pca_coordinates.csv", index=False)
    pd.DataFrame(pca_pipe.named_steps["pca"].components_.T, index=FEATURES, columns=["PC1","PC2"]).to_csv(OUT / "pca_loadings.csv")
    joblib.dump(pca_pipe, ART / "pca_preprocessor.joblib")
    fig, ax = plt.subplots(figsize=(8,5))
    ax.scatter(points[:,0],points[:,1],s=6,alpha=.35)
    ax.set(title="Teknik özelliklerin PCA gösterimi · tüm 4.009 araç",
           xlabel=f"PC1 (%{100*variance[0]:.1f} varyans; birimsiz)",
           ylabel=f"PC2 (%{100*variance[1]:.1f} varyans; birimsiz)")
    fig.tight_layout(); fig.savefig(OUT / "pca.png", dpi=140); plt.close(fig)
    neighbors = similar_vehicles(); neighbors.to_csv(OUT / "similar_vehicles.csv", index=False)
    # Arayüzde her araç seçilebilsin: sadece 4.009 × 5 matris, uzaklıklar tarayıcıda.
    robust_matrix = np.load(BASE / "data/clustering/X_clustering.npy")

    # Hedef ilişkisi yalnızca önceden ayrılmış eğitim kayıtları üzerinde.
    train = pd.read_csv(BASE / "data/regression/train_before_preprocessing.csv")
    train_filled = SimpleImputer(strategy="median").fit_transform(train[FEATURES])
    mi = mutual_info_regression(train_filled, train.price, discrete_features=[False,False,False,False,True], random_state=42)
    relations = pd.DataFrame({"feature": FEATURES, "mutual_information": mi,
        "pearson_price": [train[c].corr(train.price,method="pearson") for c in FEATURES],
        "spearman_price": [train[c].corr(train.price,method="spearman") for c in FEATURES]})
    relations.to_csv(OUT / "feature_relations.csv", index=False)
    for method in ["pearson","spearman"]:
        train[FEATURES].corr(method=method).to_csv(OUT / f"{method}_correlation.csv")
    # Birleştirme ve örnekleme: veri azaltımı zorunlu değil, ders gösterimi.
    grouped = data.groupby("brand").agg(count=("price","size"), median_price=("price","median"),median_miles=("milage","median")).sort_values("count",ascending=False)
    grouped.to_csv(OUT / "brand_aggregation.csv")
    sampling=[]
    fuel=data.fuel_type.fillna("Unknown")
    samples={"full":data.index, "random":data.sample(frac=.25,random_state=42).index,
             "stratified": data.assign(stratum=fuel).groupby("stratum",group_keys=False).sample(frac=.25,random_state=42).index}
    for name, idx in samples.items():
        proportions=fuel.loc[idx].value_counts(normalize=True)
        for label in sorted(fuel.unique()):
            sampling.append({"method":name,"fuel_type":label,"sample_size":len(idx),"proportion":float(proportions.get(label,0))})
    pd.DataFrame(sampling).to_csv(OUT / "sampling_comparison.csv",index=False)
    metadata={"pca_explained_variance_ratio":variance.tolist(),"pca_total_explained_variance":float(variance.sum()),
              "features":FEATURES,"rows":len(data),"scaling":summary,"discretization":bins,
              "relations":relations.to_dict("records"),"similar_example":neighbors.to_dict("records"),
              "similarity_matrix":robust_matrix.tolist(), "feature_source_sha256":before}
    (OUT / "results.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
    lines=["# Derslerle Bağlantılı Ek Analizler", "",
        "## Yöntem ve sonuç", "Kaynak data/used_cars_features.csv; satırlar/sütunlar değiştirilmedi. Çıktılar keşif amaçlıdır, mevcut regresyon girdilerine otomatik eklenmez.",
        "- Veri sözlüğü: 18 sütunun anlamı/birimi/ölçüm ölçeği data_dictionary.csv içinde. Model yılı aralık, mesafe/fiyat oran, marka nominal ölçektir.",
        "- Ölçekleme: aynı medyanla doldurulmuş sayısal veride Min-Max, StandardScaler, RobustScaler karşılaştırıldı; parametreler tüm veri üzerinden keşif amaçlı öğrenildi. Min-Max uç değerlere duyarlıdır; RobustScaler uçları silmez. Grafik scalers.png.",
        "- Ayrıklaştırma: mil için 4 eşit genişlik ve 4 eşit frekans aralığı, sınırları ve sayımları discretization.csv içinde. Aralıklar soldan kapalı/sağdan açık; son aralık sağdan da kapalı. Bunlar piyasa segmenti değil, öğretim amaçlı aralıklardır.",
        f"- PCA: medyan doldurma ve StandardScaler sonrası 5 özellik 2 bileşene indirildi. İlk iki bileşen toplam varyansın %{100*variance.sum():.2f}'sini temsil ediyor. PCA grafiği kümeleme sonucu değildir; açıklanan varyans tahmin başarısı değildir.",
        "- Benzer araçlar: mevcut RobustScaler matrisinde Öklid ve Manhattan mesafesi; fiyat girdiye alınmaz, kaynak araç kendisinden hariç tutulur. Arayüzde herhangi bir araç seçilebilir. Eksikleri aynı medyanla doldurmak yapay yakınlık yaratabilir; sonuçlarda doldurulan alan sayısı gösterilir.",
        "- Özellik ilişkileri: yalnızca 3.207 eğitim kaydında Pearson, Spearman ve mutual_info_regression. Silindir sayısı ayrık olarak tanımlandı. MI tahmini örnekleme/doldurma yönteminden etkilenebilir; tek başına nedensellik veya özellik silme gerekçesi değildir. Etkileşimler nedeniyle düşük tek değişken ilişkisi yararsızlığı kanıtlamaz.",
        "- Marka bazında özetleme ve yakıt türüne göre katmanlı/rastgele %25 örnekleme karşılaştırması eklendi. Örnekleme kalan tüm-veri analizini değiştirmez; 4.009 satırı azaltmak zorunlu değildir. Küçük katmanların sayıları yuvarlanabilir.",
        "", "## Ders karşılıkları", "Ders 2: ölçüm ölçekleri/veri kalitesi. Ders 3: mesafe, dönüşüm, ayrıklaştırma, PCA, örnekleme, birleştirme ve karşılıklı bilgi. Ders 5: mesafeye dayalı yöntemlerde ölçeklemenin önemi.",
        "", "## Sınırlar", "PCA/komşuluk motor sütunlarını tekrar ağırlıklandırabilir; teknik bilgiler dış kaynakla doğrulanmış değildir. Bu gösterimler satın alma veya ekspertiz önerisi değildir. PCA'da kategoriler yoktur. Hedefle özellik ilişkileri testte öğrenilmedi; otomatik özellik seçimi uygulanmadı.", ""]
    (OUT / "DERS_EKLERI_RAPORU.md").write_text("\n".join(lines),encoding="utf-8")
    assert hashlib.sha256(path.read_bytes()).hexdigest()==before
    print(f"Ders ekleri tamamlandı. PCA açıklanan varyans: %{variance.sum()*100:.2f}")


if __name__ == "__main__":
    main()
