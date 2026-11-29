"""Kayıtlı karşılaştırmayı değiştirmeden model yorumlama ve hata analizi."""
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
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold
from prepare_regression import NUMERIC, CATEGORICAL

OUT = BASE / "reports/insights"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    guarded = [BASE/'used_cars.csv', BASE/'data/models/best_price_model.joblib',
               BASE/'reports/models/results.json', BASE/'reports/models/regression_comparison.csv',
               BASE/'reports/models/test_predictions.csv']
    hashes = {str(p.relative_to(BASE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in guarded}
    result = json.loads((BASE/'reports/models/results.json').read_text(encoding='utf-8'))
    train = pd.read_csv(BASE/'data/regression/train_before_preprocessing.csv')
    test = pd.read_csv(BASE/'data/regression/test_before_preprocessing.csv')
    predictions = pd.read_csv(BASE/'reports/models/test_predictions.csv')
    assert predictions.source_csv_row.tolist() == test.source_csv_row.tolist()
    winner = result['selected_model']
    model = joblib.load(BASE/'data/models/best_price_model.joblib')
    cols = NUMERIC + CATEGORICAL
    importances = []
    # Test verisinden özellik seçilmez; sabit seçilmiş modelin eğitim CV katları.
    for fold, (a, b) in enumerate(KFold(5, shuffle=True, random_state=42).split(train), 1):
        print('Özellik etkisi, eğitim katı:', fold, flush=True)
        fitted = clone(model).fit(train.iloc[a][cols], train.price.iloc[a])
        imp = permutation_importance(fitted, train.iloc[b][cols], train.price.iloc[b],
                                    scoring='neg_mean_absolute_error', n_repeats=3, random_state=42, n_jobs=1)
        importances.append(imp.importances)
    samples = np.concatenate(importances, axis=1)
    importance = pd.DataFrame({'feature': cols, 'MAE_increase': samples.mean(axis=1),
                               'std': samples.std(axis=1)}).sort_values('MAE_increase', ascending=False)
    importance.to_csv(OUT/'feature_importance.csv', index=False)
    fig, ax = plt.subplots(figsize=(11,6))
    ax.barh(importance.feature, importance.MAE_increase, xerr=importance['std'])
    ax.invert_yaxis(); ax.axvline(0,color='black',linewidth=.7)
    ax.set(title='Seçilen modelde özellik karıştırma etkisi · yalnız eğitim CV katları',
           xlabel='MAE artışı ± tekrar/katlar arası std ($ gösterimi)', ylabel='Özgün girdi sütunu')
    fig.tight_layout(); fig.savefig(OUT/'feature_importance.png',dpi=140); plt.close(fig)

    frame = test.copy()
    frame['prediction'] = predictions[winner].to_numpy()
    frame['residual'] = frame.price-frame.prediction
    frame['absolute_error'] = frame.residual.abs()
    cuts = {'price_q1': float(train.price.quantile(1/3)), 'price_q2':float(train.price.quantile(2/3)),
            'model_year_median':float(train.model_year.median()), 'miles_median':float(train.milage.median())}
    frame['price_group'] = pd.cut(frame.price,[-np.inf,cuts['price_q1'],cuts['price_q2'],np.inf],
                                  labels=['Alt fiyat aralığı','Orta fiyat aralığı','Üst fiyat aralığı'],right=True)
    frame['year_group'] = np.where(frame.model_year<=cuts['model_year_median'],'Model yılı medyanı ve altı','Model yılı medyanının üstü')
    frame['miles_group'] = np.where(frame.milage<=cuts['miles_median'],'Mesafe medyanı ve altı','Mesafe medyanının üstü')
    grouped=[]
    for col in ['price_group','year_group','miles_group']:
        for label, group in frame.groupby(col, observed=True):
            grouped.append({'dimension':col,'group':str(label),'count':len(group),
                'MAE':float(group.absolute_error.mean()), 'median_absolute_error':float(group.absolute_error.median()),
                'RMSE':float(np.sqrt(np.mean(group.residual**2))), 'mean_residual':float(group.residual.mean())})
    groups = pd.DataFrame(grouped); groups.to_csv(OUT/'error_groups.csv',index=False)
    for col in ['price_group','year_group','miles_group']:
        subset=groups[groups.dimension==col]
        assert subset['count'].sum()==len(test)
        np.testing.assert_allclose(np.average(subset.MAE,weights=subset['count']),frame.absolute_error.mean())
    fig,ax=plt.subplots(figsize=(11,5))
    ax.barh(groups['group'],groups.MAE);ax.invert_yaxis()
    ax.set(title='Seçilen modelin test hatası · 802 araç, gruplar ayrı boyutlardır',
           xlabel='Ortalama mutlak hata ($ gösterimi)',ylabel='Eğitimden sabitlenen eşiklerle grup')
    fig.tight_layout();fig.savefig(OUT/'error_groups.png',dpi=140);plt.close(fig)
    source=pd.read_csv(BASE/'data/used_cars_features.csv')
    records=[]
    for i,row in test.iterrows():
        original=source.iloc[int(row.source_csv_row)-2]
        records.append({'source_csv_row':int(row.source_csv_row),'brand':str(row.brand),
            'model':str(original['model']),'model_year':int(row.model_year),'miles':int(row.milage),
            'actual_price':float(row.price),'predictions':{name:float(predictions[name].iloc[i]) for name in predictions.columns if name not in ['source_csv_row','actual_price']}})
    largest=frame.nlargest(10,'absolute_error')[['source_csv_row','price','prediction','absolute_error']]
    largest.to_csv(OUT/'largest_errors.csv',index=False)
    payload={'selected_model':winner,'importance':importance.to_dict('records'),'groups':grouped,
             'cutoffs_from_training':cuts,'records':records,'models':list(records[0]['predictions']),
             'protected_sha256':hashes,'importance_scope':'training 5-fold validation; 3 permutations per fold; fixed selected parameters'}
    (OUT/'results.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    top=importance.iloc[0]
    lines=['# Modeli Anlama ve Örnek Tahminler','',
        'Hocanın istediği beş algoritma, CV/test karşılaştırması ve kazanan seçimi aynen korundu. Kayıtlı model yeniden ayarlanmadı.',
        '## Özellik etkisi',
        'Sabit seçilmiş model, eğitim verisinin beş katında yeniden kopyalanıp eğitildi. Her katın ön işlemesi yalnız o katın eğitiminde öğrenildi; doğrulama sütunları üç kez karıştırılarak MAE artışı hesaplandı. Bu kopyalar kayıtlı modeli değiştirmez.',
        f'En yüksek ortalama etki: {top.feature} (MAE artışı {top.MAE_increase:.2f}).',
        'Etki nedensellik değildir. İlişkili motor değişkenleri birbirinin etkisini örtebilir; negatif değer karıştırmanın bu örneklerde hatayı azalttığını gösterir. Aynı CV model seçiminde de kullanıldığı için bu bağımsız bir değerlendirme değildir. Std güven aralığı değildir. Otomatik sütun silinmedi.',
        '## Model hangi araçlarda zorlanıyor?',
        'Fiyat üçte birlik sınırları, yıl ve mesafe medyanları sadece eğitim verisinden alındı. Test gruplarında MAE, medyan mutlak hata, RMSE ve ortalama artık raporlandı. Fiyat grubu sadece sonradan hata analizi içindir; model girdisi değildir.',
        'Yıl grupları gerçek araç yaşı değildir; veri toplama tarihi bilinmiyor. Grupların örnek sayıları farklıdır, uç değerler ortalamayı etkileyebilir. Bu sonuçlarla yeniden model/parametre seçilmedi.',
        '```text',groups.round(2).to_string(index=False),'```',
        '## Gerçek fiyat ve tahmin ekranı',
        'Arayüzde testteki 802 araçtan biri ve kayıtlı yedi yöntem sonucundan biri seçilir. Gerçek fiyat, tahmin, yönlü ve mutlak hata görünür. Bu ekran yeni kullanıcı girdisine canlı tahmin yapmaz, kayıtlı test sonuçlarını gösterir. Fiyat bilgisi tahminin girdisi değildir.',
        '## Sonuç ve sınırlar',
        'CV MAE ile Gradient Boosting seçildi; test MAE’sinde Random Forest daha düşük. Bu farklılık gizlenmedi. Uç fiyatlar nedeniyle düşük test R² ve yüksek RMSE var; tüm araçlar için güvenilir piyasa fiyatı verdiği iddia edilemez.',
        'Mevcut test hataları artık inceleme amaçlı görüldü; gelecekte bu bulgularla model geliştirilecekse yeni bağımsız değerlendirme verisi veya uygun iç içe doğrulama gerekir.',
        'Kaynaklar, beş modelin karşılaştırma dosyaları ve kayıtlı seçili model SHA-256 ile kontrol edildi; değişmedi.','']
    (OUT/'YORUMLAMA_RAPORU.md').write_text('\n'.join(lines),encoding='utf-8')
    for relative,expected in hashes.items():
        assert hashlib.sha256((BASE/relative).read_bytes()).hexdigest()==expected
    print('Yorumlama eklendi; mevcut modeller, karşılaştırma ve ham veri korundu.')


if __name__=='__main__':
    main()
