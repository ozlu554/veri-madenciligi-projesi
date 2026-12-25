# Parametre Duyarlılığı ve Hedef Dönüşümü

Yalnız eğitim verisindeki 5 katlı doğrulama sonuçları kullanıldı; test verisi okunmadı. Her satırda tek parametre değişir, diğerleri seçilen değerde sabittir.

## Parametrelerin etkisi
- **kNN Regresyon, `n_neighbors`:** en düşük CV MAE 10.588 (5), en yüksek 12.455 (35); fark 1.867. Seçilen ayarda eğitim MAE 1.
- **Regresyon Ağacı, `max_depth`:** en düşük CV MAE 12.893 (12), en yüksek 17.826 (3); fark 4.933. Seçilen ayarda eğitim MAE 6.184.
- **Random Forest, `min_samples_leaf`:** en düşük CV MAE 9.566 (1), en yüksek 11.679 (4); fark 2.113. Seçilen ayarda eğitim MAE 3.553.
- **Gradient Boosting, `n_estimators`:** en düşük CV MAE 8.711 (600), en yüksek 9.605 (80); fark 894. Seçilen ayarda eğitim MAE 2.673.
- **Gradient Boosting, `max_depth`:** en düşük CV MAE 8.711 (5), en yüksek 9.370 (8); fark 660. Seçilen ayarda eğitim MAE 2.673.
- **SVR (RBF), `C`:** en düşük CV MAE 8.740 (30), en yüksek 12.307 (0.3); fark 3.567. Seçilen ayarda eğitim MAE 6.233.

Eğitim hatası düşerken doğrulama hatası düşmüyorsa ek karmaşıklık genellemeye yaramıyor demektir (aşırı öğrenme). Uzaklık ağırlıklı kNN'de eğitim hatasının sıfıra yakın olması beklenir: her kayıt kendi en yakın komşusudur.

## Hedefi log(1 + fiyat) yapmak
```text
hedef                  ham    log1p  log_kazanci
model                                           
Gradient Boosting   8955.0   8711.0        244.0
SVR (RBF)           9777.0   8740.0       1037.0
Random Forest       9566.0   9842.0       -275.0
kNN Regresyon      10758.0  10588.0        170.0
Lineer Regresyon   15668.0  11526.0       4142.0
Regresyon Ağacı    13102.0  12893.0        209.0
```
`log_kazanci` pozitifse log hedef o algoritmada doğrulama MAE'sini düşürmüştür. Her algoritma için hedef ölçeği de bir ayar olarak CV ile seçildi.
