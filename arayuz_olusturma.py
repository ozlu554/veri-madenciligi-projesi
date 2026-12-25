"""Mevcut CSV ve raporlardan çevrimdışı sunum arayüzü üretir; analiz çalıştırmaz."""
import csv
import base64
import json
from pathlib import Path
from datetime import datetime, timezone

BASE = Path(__file__).resolve().parent


def build():
    tables = {}
    for key, relative in [('raw', 'used_cars.csv'), ('clean', 'data/used_cars_cleaned.csv'),
                          ('features', 'data/used_cars_features.csv')]:
        with (BASE / relative).open(encoding='utf-8-sig', newline='') as handle:
            reader = csv.reader(handle)
            tables[key] = {'columns': next(reader), 'rows': list(reader)}
    reports = {}
    for key, relative in [('eda', 'eda/EDA_RAPORU.md'), ('clean', 'cleaning/TEMIZLEME_RAPORU.md'),
                          ('features', 'features/OZELLIK_RAPORU.md'),
                          ('regression', 'regression/REGRESYON_HAZIRLIK_RAPORU.md'),
                          ('clustering', 'clustering/KUMELEME_HAZIRLIK_RAPORU.md')]:
        reports[key] = (BASE / 'reports' / relative).read_text(encoding='utf-8')
    manifests = {key: json.loads((BASE / 'data' / key / 'manifest.json').read_text(encoding='utf-8'))
                 for key in ['regression', 'clustering']}
    payload = {'tables': tables, 'reports': reports, 'manifests': manifests,
               'generated': datetime.now(timezone.utc).isoformat()}
    # Yeni deney sonuçları varsa çevrimdışı HTML içine göm; dosya fetch edilmez.
    model_results = BASE / 'reports' / 'models' / 'results.json'
    course_results = BASE / 'reports' / 'course' / 'results.json'
    if model_results.exists() and course_results.exists():
        payload['models'] = json.loads(model_results.read_text(encoding='utf-8'))
        payload['course'] = json.loads(course_results.read_text(encoding='utf-8'))
        payload['extra_images'] = {}
        for key, relative in [('comparison', 'models/model_comparison.png'),
                              ('diagnostics', 'models/prediction_diagnostics.png'),
                              ('tree', 'models/regression_tree.png'),
                              ('roc', 'models/classification_roc.png'),
                              ('sensitivity', 'sensitivity/parameter_sensitivity.png'),
                              ('target', 'sensitivity/target_transform.png'),
                              ('pca', 'course/pca.png'), ('scalers', 'course/scalers.png')]:
            payload['extra_images'][key] = 'data:image/png;base64,' + base64.b64encode(
                (BASE / 'reports' / relative).read_bytes()).decode('ascii')
        payload['dictionary'] = list(csv.DictReader((BASE / 'reports/course/data_dictionary.csv').open(encoding='utf-8')))
        payload['reports']['models'] = (BASE / 'reports/models/MODEL_RAPORU.md').read_text(encoding='utf-8')
        payload['reports']['course'] = (BASE / 'reports/course/DERS_EKLERI_RAPORU.md').read_text(encoding='utf-8')
        insights_path = BASE / 'reports/insights/results.json'
        if insights_path.exists():
            payload['insights'] = json.loads(insights_path.read_text(encoding='utf-8'))
            for key in ['feature_importance', 'error_groups']:
                payload['extra_images'][key] = 'data:image/png;base64,' + base64.b64encode(
                    (BASE / 'reports/insights' / (key + '.png')).read_bytes()).decode('ascii')
            payload['reports']['insights'] = (BASE / 'reports/insights/YORUMLAMA_RAPORU.md').read_text(encoding='utf-8')
    encoded = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    template = (BASE / 'arayuz' / 'sablon.html').read_text(encoding='utf-8')
    output = BASE / 'arayuz' / 'index.html'
    model_js = (BASE / 'arayuz/model_sonuclari.js').read_text(encoding='utf-8') if 'models' in payload else ''
    output.write_text(template.replace('__PROJECT_DATA__', encoded).replace('__MODEL_RESULTS_JS__', model_js), encoding='utf-8')
    print('Arayüz hazır:', output)
    print('Tarayıcıda açın. Kaynak veri değişmedi; analiz veya model eğitimi yapılmadı.')


if __name__ == '__main__':
    build()
