"""Notebook'un kullanıcı hücrelerini korur, yeni sonuç bölümlerini günceller.

Bu yardımcı mevcut JSON/CSV/PNG sonuçlarını okur; model eğitmez. Eklenen
Python hücreleri doğrudan çalıştırılarak çıktı kaydedilir. Jupyter çekirdeği
kurulumu yerine geçmez; eski hücreler/çıktılar olduğu gibi korunur.
"""
import base64
import contextlib
import io
import json
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
NOTEBOOK = BASE / "Veri_Madenciligi_Adim_Adim.ipynb"
TAG = "course-model-extension"


def main():
    doc = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    doc["cells"] = [c for c in doc["cells"] if TAG not in c.get("metadata", {}).get("tags", [])]
    # Önceki hazırlık anlatımını tarihsel kapsam olarak koru.
    first = doc["cells"][0]
    intro = "\n\n**Güncelleme:** İlk 1–7 bölümler veri hazırlığını anlatır. Sondaki 8–13 bölümlerde ders ekleri, beş regresyon algoritması ve performans karşılaştırması vardır. Artık kayıtlı eğitilmiş modeller mevcuttur.\n"
    text = "".join(first["source"])
    if "**Güncelleme:**" not in text:
        first["source"] = (text + intro).splitlines(keepends=True)
    environment = {"BASE": BASE, "pd": pd, "json": json, "base64": base64}

    def md(text):
        doc["cells"].append({"cell_type": "markdown", "metadata": {"tags": [TAG]}, "source": text.splitlines(keepends=True)})

    count = max([c.get("execution_count") or 0 for c in doc["cells"] if c["cell_type"] == "code"] + [0])

    def code(source):
        nonlocal count
        count += 1
        outputs = []
        def display(value, raw=False):
            if raw:
                mime = value
            elif isinstance(value, pd.DataFrame):
                mime = {"text/plain": value.to_string(), "text/html": value.to_html(index=False)}
            else:
                mime = {"text/plain": str(value)}
            outputs.append({"output_type": "display_data", "data": mime, "metadata": {}})
        environment["display"] = display
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            exec(compile(source, "notebook-extension", "exec"), environment)
        if stream.getvalue():
            outputs.append({"output_type": "stream", "name": "stdout", "text": stream.getvalue().splitlines(keepends=True)})
        doc["cells"].append({"cell_type": "code", "metadata": {"tags": [TAG]}, "execution_count": count,
                             "source": source.splitlines(keepends=True), "outputs": outputs})

    md("## 8. Ders bağlantısı ve veri sözlüğü\n**Ne/Neden?** Ölçüm ölçeklerini ve birimleri açıklarız. Nominal marka ortalaması anlamlı değildir; model yılı aralık, mesafe oran ölçeğindedir.\nBu ek hücreler hazır sonuçları okur; Run All yeniden eğitim başlatmaz. Eğitim kodu `train_models.py`, ders analizleri `course_extensions.py` içindedir.\n")
    code("display(pd.read_csv(BASE / 'reports/course/data_dictionary.csv'))\n")
    md("## 9. Ölçekleme ve ayrıklaştırma\n**Yöntem:** Aynı veride Min-Max, StandardScaler ve RobustScaler; mil için 4 eşit genişlik / 4 eşit frekans aralığı.\n**Neden?** Ölçek ve uç değer etkisini görmek. Bu keşif deneyleri mevcut model girdilerine otomatik eklenmez.\n")
    code("display(pd.read_csv(BASE / 'reports/course/scaling_comparison.csv').round(4))\ndisplay(pd.read_csv(BASE / 'reports/course/discretization.csv'))\ndisplay({'image/png': base64.b64encode((BASE / 'reports/course/scalers.png').read_bytes()).decode()}, raw=True)\n")
    md("## 10. PCA, özellik ilişkileri ve benzer araçlar\n**Yöntem:** 5 teknik özellikten StandardScaler sonrası 2 PCA bileşeni. Fiyat girdi değildir; grafik kümeleme sonucu sayılmaz.\nPearson, Spearman ve karşılıklı bilgi yalnızca eğitim kayıtlarında hesaplandı. Benzer araçlar ise mevcut RobustScaler girdisinde Öklid/Manhattan ile bulunur; kendisi hariç tutulur.\n")
    code("course = json.loads((BASE / 'reports/course/results.json').read_text(encoding='utf-8'))\nprint('PCA açıklanan varyans toplamı:', round(course['pca_total_explained_variance'] * 100, 2), '%')\ndisplay({'image/png': base64.b64encode((BASE / 'reports/course/pca.png').read_bytes()).decode()}, raw=True)\ndisplay(pd.read_csv(BASE / 'reports/course/feature_relations.csv').round(4))\nfrom course_extensions import similar_vehicles\ndisplay(similar_vehicles(index=0))\n")
    md("## 11. Beş regresyon algoritması ve model seçimi\n**Yöntem:** Lineer, kNN, regresyon ağacı, Random Forest, Gradient Boosting. Medyan başlangıç ve log-hedefli lineer deney ayrıca ölçüldü.\n**Neden?** Hazırlanan verinin fiyat tahmininde ne kadar işe yaradığını karşılaştırmak. 5 katlı CV eğitim verisinde yapılır; her katın ön işlemesi kendi eğitiminde öğrenilir. Seçim CV MAE ile dondurulduktan sonra test ölçülür.\n")
    code("models = json.loads((BASE / 'reports/models/results.json').read_text(encoding='utf-8'))\nprint('Eğitim CV MAE ile seçilen:', models['selected_model'])\nscores = pd.read_csv(BASE / 'reports/models/regression_comparison.csv')\ndisplay(scores[['model','cv_MAE','cv_MAE_std','cv_train_MAE','test_MAE','test_RMSE','test_R2']].round(3))\ndisplay({'image/png': base64.b64encode((BASE / 'reports/models/model_comparison.png').read_bytes()).decode()}, raw=True)\n")
    md("### Eğitim/doğrulama farkı ve test hataları\nMAE/RMSE fiyat birimindedir. R² yüzde doğruluk değildir. Testte daha iyi görünen bir model seçimi değiştirmek için kullanılmaz. Uç fiyatların korunması test RMSE'sini büyütebilir. Ağaç görselindeki eşikler dönüştürülmüş girdilere aittir.\n")
    code("display({'image/png': base64.b64encode((BASE / 'reports/models/prediction_diagnostics.png').read_bytes()).decode()}, raw=True)\ndisplay({'image/png': base64.b64encode((BASE / 'reports/models/regression_tree.png').read_bytes()).decode()}, raw=True)\ndepth = pd.read_csv(BASE / 'reports/models/tree_complexity.csv')\ndisplay(depth[['param_model__max_depth','param_model__min_samples_leaf','mean_train_MAE','mean_test_MAE']].rename(columns={'mean_train_MAE':'neg_train_MAE','mean_test_MAE':'neg_validation_MAE'}))\nprint('Scikit-learn CV tablosu kayıp skorlarını eksi işaretle saklar; mutlak hata için işaret ters çevrilir.')\n")
    md("## 12. Ayrı fiyat grubu sınıflandırması\n**Yöntem:** Eğitim fiyat medyanı eşiği; ağaç, kNN, GaussianNB ve çoğunluk başlangıç yöntemi. Sınıflar gerçek piyasa segmenti değildir. Fiyat girdiden çıkarılır.\nCV macro-F1 ile seçim, testte confusion matrix/precision/recall/F1/ROC-AUC raporlaması. Naive Bayes'in bağımsızlık/dağılım varsayımları sınırlıdır.\n")
    code("classification = models['classification']\nprint(classification['description'])\nprint('CV ile seçilen:', classification['selected_by_cv'])\ndisplay(pd.DataFrame(classification['scores'])[['model','cv_macro_F1','test_accuracy','test_macro_F1','test_ROC_AUC']].round(3))\nfor row in classification['scores']:\n print(row['model'], 'karışıklık matrisi:', row['confusion_matrix'])\n display(pd.DataFrame(row['classification_report']).T)\ndisplay({'image/png': base64.b64encode((BASE / 'reports/models/classification_roc.png').read_bytes()).decode()}, raw=True)\n")
    md("## 13. Örnekleme, toplulaştırma ve son yorum\nRastgele/katmanlı örneklemede yakıt oranları ve marka bazında medyanlar raporlandı. Asıl 4.009 kayıt azaltılmadı.\nPCA/komşuluk teknik verideki eksik doldurmadan etkilenir. Uç fiyatlar ve EDA'nın önceden tüm veri üzerinde yapılması genelleme iddiasını sınırlar. Model başarı garantisi verilmez.\n")
    code("display(pd.read_csv(BASE / 'reports/course/sampling_comparison.csv').round(4))\ndisplay(pd.read_csv(BASE / 'reports/course/brand_aggregation.csv').head(10))\nprint((BASE / 'reports/models/MODEL_RAPORU.md').read_text(encoding='utf-8'))\n")
    if (BASE / 'reports/insights/results.json').exists():
        md("## 14. Modeli anlamak ve test tahminlerini incelemek\nHocanın istediği beş algoritmalı karşılaştırma aynen korunur. Kayıtlı model ve önceki skorlar değiştirilmez.\n**Yöntem:** Sabit seçilmiş modelin eğitim CV katlarında sütunları karıştırıp MAE değişimini ölçmek; test hatalarını eğitimden sabitlenmiş fiyat/yıl/mesafe gruplarında incelemek. Etki nedensellik değildir; ilişkili özellikler birbirini örtebilir. Bu inceleme model seçimi için testin tekrar kullanılması değildir.\n")
        code("insights = json.loads((BASE / 'reports/insights/results.json').read_text(encoding='utf-8'))\ndisplay(pd.DataFrame(insights['importance']).round(3))\ndisplay({'image/png': base64.b64encode((BASE / 'reports/insights/feature_importance.png').read_bytes()).decode()}, raw=True)\ndisplay(pd.DataFrame(insights['groups']).round(2))\ndisplay({'image/png': base64.b64encode((BASE / 'reports/insights/error_groups.png').read_bytes()).decode()}, raw=True)\n")
        md("### Örnek tahmin: gerçek fiyat, kayıtlı tahmin ve hata\nAşağıdaki `record_index` değişkenini 0–801 arasında değiştirerek test araçlarına bakabilirsiniz. Arayüzde aynı işlem seçim kutularıyla yapılır. Bu kayıtlı test sonucu gösterimidir; yeni araç ekspertizi değildir.\n")
        code("record_index = 0\nrecord = insights['records'][record_index]\nprint(record['brand'], record['model'], record['model_year'], '| kaynak satır:', record['source_csv_row'])\ndisplay(pd.DataFrame([{'Yöntem': name, 'Gerçek fiyat': record['actual_price'], 'Tahmin': value, 'Mutlak hata': abs(record['actual_price']-value)} for name, value in record['predictions'].items()]).round(2))\nprint((BASE / 'reports/insights/YORUMLAMA_RAPORU.md').read_text(encoding='utf-8'))\n")
    NOTEBOOK.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("Notebook'un önceki hücreleri korundu; ek hücreler Python ile çalıştırıldı ve sonuçlar kaydedildi.")


if __name__ == "__main__":
    main()
