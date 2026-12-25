"""Yeni ders ve model çıktılarını yeniden eğitim yapmadan doğrular."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dosya_ozeti import ozet
from course_extensions import similar_vehicles
from prepare_regression import NUMERIC, CATEGORICAL

BASE = Path(__file__).resolve().parent


def main():
    r=json.loads((BASE/'reports/models/results.json').read_text(encoding='utf-8'))
    scores=pd.read_csv(BASE/'reports/models/regression_comparison.csv')
    algorithms=set(scores.model)-{'Medyan başlangıç'}
    assert len(algorithms)>=6 and len(scores)==len(algorithms)+1 and r['selected_model']==scores.sort_values('cv_MAE').iloc[0]['model']
    for relative, expected in r['source_sha256'].items():
        assert ozet(BASE/relative)==expected
    test=pd.read_csv(BASE/'data/regression/test_before_preprocessing.csv')
    train=pd.read_csv(BASE/'data/regression/train_before_preprocessing.csv')
    assert set(test.source_csv_row).isdisjoint(train.source_csv_row)
    pred=pd.read_csv(BASE/'reports/models/test_predictions.csv')
    assert pred.source_csv_row.tolist()==test.source_csv_row.tolist()
    np.testing.assert_array_equal(pred.actual_price.to_numpy(),test.price.to_numpy())
    loaded=joblib.load(BASE/'data/models/best_price_model.joblib')
    p=loaded.predict(test[NUMERIC+CATEGORICAL])
    np.testing.assert_allclose(p,pred[r['selected_model']].to_numpy())
    assert 'price' not in loaded.feature_names_in_
    for _,row in scores.iterrows():
        vals=pred[row['model']]
        assert np.isfinite(vals).all()
        np.testing.assert_allclose([mean_absolute_error(test.price,vals),np.sqrt(mean_squared_error(test.price,vals)),r2_score(test.price,vals)],
                                   [row.test_MAE,row.test_RMSE,row.test_R2])
    effect=pd.read_csv(BASE/'reports/models/outlier_effect.csv').set_index('model')
    kept=pred[pred.source_csv_row!=r['test_error_diagnostics']['largest_error_source_csv_row']]
    assert len(kept)==len(test)-1
    for name in scores.model:
        np.testing.assert_allclose(effect.loc[name,'R2_kayitsiz'],r2_score(kept.actual_price,kept[name]))
    for row in r['classification']['scores']:
        assert np.array(row['confusion_matrix']).sum()==len(test)
        assert 0<=row['test_macro_F1']<=1 and 0<=row['test_ROC_AUC']<=1
    assert r['classification']['threshold']==train.price.median()
    c=json.loads((BASE/'reports/course/results.json').read_text(encoding='utf-8'))
    matrix=np.array(c['similarity_matrix'])
    assert matrix.shape==(4009,5) and np.isfinite(matrix).all()
    np.testing.assert_allclose(matrix,np.load(BASE/'data/clustering/X_clustering.npy'))
    pca=pd.read_csv(BASE/'data/course/pca_coordinates.csv')
    assert pca.shape==(4009,3) and 0<c['pca_total_explained_variance']<=1
    dictionary=pd.read_csv(BASE/'reports/course/data_dictionary.csv')
    features=pd.read_csv(BASE/'data/used_cars_features.csv')
    assert dictionary.column.tolist()==features.columns.tolist()
    restored=joblib.load(BASE/'data/course/pca_preprocessor.joblib').transform(features[c['features']])
    np.testing.assert_allclose(restored,pca[['PC1','PC2']].to_numpy(),atol=1e-12)
    for index in [0,200,4008]:
        neighbors=similar_vehicles(index)
        assert len(neighbors)==10 and (neighbors.source_csv_row!=index+2).all()
        for _,group in neighbors.groupby('metric'):
            assert group.distance.is_monotonic_increasing
    bins=pd.read_csv(BASE/'reports/course/discretization.csv')
    assert (bins.groupby('method')['count'].sum()==4009).all()
    n=json.loads((BASE/'Veri_Madenciligi_Adim_Adim.ipynb').read_text(encoding='utf-8'))
    assert not any(o.get('output_type')=='error' for cell in n['cells'] for o in cell.get('outputs',[]))
    html=(BASE/'arayuz/index.html').read_text(encoding='utf-8')
    assert '__MODEL_RESULTS_JS__' not in html and '__PROJECT_DATA__' not in html
    insight_path=BASE/'reports/insights/results.json'
    if insight_path.exists():
        insight=json.loads(insight_path.read_text(encoding='utf-8'))
        for relative, expected in insight['protected_sha256'].items():
            assert ozet(BASE/relative)==expected,relative
        assert insight['selected_model']==r['selected_model'] and len(insight['records'])==len(test)
        imp=pd.DataFrame(insight['importance'])
        assert set(imp.feature)==set(NUMERIC+CATEGORICAL)
        assert np.isfinite(imp[['MAE_increase','std']].to_numpy()).all()
        for rec,(_,row) in zip(insight['records'],pred.iterrows()):
            assert rec['source_csv_row']==int(row.source_csv_row)
            assert rec['actual_price']==row.actual_price
            for name,value in rec['predictions'].items():
                np.testing.assert_allclose(value,row[name])
        for _,group in pd.DataFrame(insight['groups']).groupby('dimension'):
            assert group['count'].sum()==len(test)
            np.testing.assert_allclose(np.average(group.MAE,weights=group['count']),r['selected_test_metrics']['MAE'])
        assert 'prediction-car' in html and 'prediction-model' in html
        print('Yorumlama kontrolü geçti: önceki modeller/skorlar korundu; 802 örnek tahmin ve grup hataları eşleşti.')
    assert (BASE/'reports/sensitivity/parameter_sensitivity.png').exists()
    print(f'{len(algorithms)} algoritma ve medyan başlangıç karşılaştırması doğrulandı.')
    print('EK KONTROLLER GEÇTİ: kaydedilen model yeniden yüklendi; test skorları tekrar hesaplandı.')
    print('PCA, benzerlik, aralık sayıları, kaynak bütünlüğü ve Notebook/HTML çıktı kontrolleri geçti.')


if __name__=='__main__':
    main()
