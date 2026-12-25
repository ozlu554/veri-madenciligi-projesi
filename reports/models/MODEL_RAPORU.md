# Algoritma ve Performans Karşılaştırması

## Problem ve yöntem
Hedef araç fiyatıdır. Altı algoritma (lineer regresyon, kNN, regresyon ağacı, Random Forest, Gradient Boosting, SVR) ve medyan başlangıç yöntemi karşılaştırıldı.
Önceden ayrılmış 3.207 eğitim / 802 test kaydı aynen korundu. Eğitimde 5 katlı KFold (shuffle=True, seed=42) uygulandı.
Her CV katında doldurma/kodlama/ölçekleme yeniden yalnızca o katın eğitiminde öğrenildi. Hazır X_train matrisiyle CV yapılmadı.
Her algoritmada hedef ölçeği de (ham fiyat veya log1p) bir ayar olarak denendi; tahminler özgün fiyat birimine geri çevrilip ölçüldü. Karşılaştırma target_transform.csv içindedir.
Parametre aralıkları kodda sabittir. En iyi ayar aralığın ucunda çıktığında aralık yalnız CV sonucuna bakılarak genişletildi; grid_edge sütunu uçta kalan ayar olup olmadığını gösterir. Model/parametre seçimi ortalama doğrulama MAE'sine göre yapıldı. Test sonuçları ancak seçim dondurulduktan sonra üretildi; modellerin test sıralaması seçim amacıyla kullanılmadı.

## Sonuçlar
```text
            model    cv_MAE  cv_MAE_std  test_MAE  test_MedAE  test_MAPE  test_RMSE  test_R2
Gradient Boosting  8710.559    1452.365 16309.667    3730.215      0.211 132776.808    0.137
        SVR (RBF)  8740.056    1440.977 15593.508    3925.433      0.213 129179.108    0.184
    Random Forest  9566.325    1201.898 16435.363    4499.805      0.266 131573.223    0.153
    kNN Regresyon 10587.550    1362.001 17326.903    4725.856      0.269 130525.373    0.166
 Lineer Regresyon 11526.364    1462.639 19438.542    5002.493      0.271 137575.457    0.074
  Regresyon Ağacı 12893.451    1981.893 19270.041    5711.854      0.308 128589.126    0.191
 Medyan başlangıç 25641.250    2553.012 32865.970   14927.500      0.908 144218.917   -0.018
```
Seçilen ayarlar:
- Gradient Boosting: `{"hedef": "log1p", "loss": "squared_error", "max_depth": 5, "n_estimators": 600}` (60 ayar denendi)
- SVR (RBF): `{"hedef": "log1p", "C": 30, "epsilon": 0.1, "gamma": 0.03}` (90 ayar denendi)
- Random Forest: `{"hedef": "ham", "max_depth": null, "max_features": 0.2, "min_samples_leaf": 1}` (72 ayar denendi)
- kNN Regresyon: `{"hedef": "log1p", "n_neighbors": 5, "p": 1, "weights": "distance"}` (64 ayar denendi)
- Lineer Regresyon: `{"hedef": "log1p"}` (2 ayar denendi)
- Regresyon Ağacı: `{"hedef": "log1p", "max_depth": 12, "min_samples_leaf": 2}` (96 ayar denendi)
- Medyan başlangıç: `{"hedef": "ham"}` (1 ayar denendi)

**Seçilen yöntem: Gradient Boosting.** Seçim CV MAE'sine dayanır; bu veri/bölme/ızgara dışındaki üstünlüğü kanıtlamaz. İkinci sıradaki SVR (RBF) ile CV MAE farkı 29.50; katlar arası standart sapma 1452.36 olduğundan fark küçük sayılmalıdır. Testte en düşük MAE: SVR (RBF) (15593.51); seçim buna göre değiştirilmedi.
MAE ortalama mutlak hata, RMSE büyük hatalara daha duyarlı karekök hata; ikisi hedefin fiyat birimindedir. R² yüzde doğruluk değildir ve negatif olabilir. MedAE (medyan mutlak hata) tek bir uç kayıttan etkilenmez; MAPE fiyatın oranı cinsinden ortalama hatadır (0,21 = %21).
CV standart sapması katlar arasındaki değişimi gösterir, güven aralığı değildir. Aynı CV'de çok sayıda aday arasından seçilen skor iyimser olabilir; sabit test nihai değerlendirmedir.
En büyük karesel hata kaynak CSV satırı 695: gerçek fiyat 2954083.00, tahmin 19429.00. Bu kayıt toplam test karesel hatasının %60.91'sini oluşturur; eğitimdeki en büyük fiyat 749950.00. Kayıt silinmedi, model buna bakılarak yeniden ayarlanmadı.

## Tek kaydın etkisi
Asıl sonuç yukarıdaki tüm test tablosudur. Aşağıda aynı tahminler, 695. satırdaki kayıt ölçüm dışı bırakılarak yeniden puanlandı; model yeniden eğitilmedi ve seçim değişmedi. Bu fiyat aynı marka/model için olağandışı olduğundan hatalı giriş olabilir, fakat dış kaynakla doğrulanmadı.
```text
            model   MAE_tum  MAE_kayitsiz   RMSE_tum  RMSE_kayitsiz  R2_tum  R2_kayitsiz
Gradient Boosting 16309.667     12666.290 132776.808      83065.561   0.137        0.305
        SVR (RBF) 15593.508     11943.258 129179.108      76948.987   0.184        0.403
    Random Forest 16435.363     12811.990 131573.223      81838.192   0.153        0.325
    kNN Regresyon 17326.903     13676.702 130525.373      79112.432   0.166        0.369
 Lineer Regresyon 19438.542     15803.534 137575.457      90691.818   0.074        0.171
  Regresyon Ağacı 19270.041     15634.310 128589.126      76335.946   0.191        0.413
 Medyan başlangıç 32865.970     29258.084 144218.917     100797.163  -0.018       -0.024
```

## Eğitim–doğrulama farkı ve yorumlama
Ağaçların eğitim/doğrulama skorları ve derinlik/yaprak parametreleri tree_complexity.csv içindedir; ilk seviyeleri regression_tree.png gösterir.
Ağaçtaki eşikler ön işlenmiş/standartlaştırılmış özelliklere aittir; ham mil/fiyat birimi gibi okunmamalıdır. Bu bir regresyon ağacıdır: Gini/entropi değil hata azalması kullanır.
Negatif lineer fiyat tahminleri kırpılmadı; sayıları karşılaştırma CSV'sinde raporlanır. Uç fiyatlar silinmedi. Log hedefle eğitilen ağaçta yaprak değerleri log(1+fiyat) birimindedir.

## Ayrı sınıflandırma deneyi
Eğitim fiyat medyanı 31300.00 eşik alındı: 0=eşiğin altı, 1=eşiğe eşit/üstü. Bu yapay bir ders etiketi, gerçek ucuz/pahalı veya lüks araç sınıfı değildir.
Karar ağacı, kNN ve Gaussian Naive Bayes; çoğunluk başlangıç yöntemiyle karşılaştırıldı. Seçim eğitimde 5 katlı StratifiedKFold macro-F1 ile yapıldı.
Fiyat, fiyat grubu ve kayıt numarası girdilere alınmadı. Her katın ön işlemesi kendi eğitiminde öğrenildi. GaussianNB için sayısal/one-hot girdiler kullanıldı; normal dağılım ve koşullu bağımsızlık varsayımları tam karşılanmayabilir.
Karışıklık matrisi, accuracy, macro-F1, sınıf bazlı precision/recall/F1 ve ROC-AUC classification_results.json içindedir. Yeniden örnekleme yapılmadı; sınıf sayıları raporlandı.

## Kaynaklar ve sınırlar
Ders 4: karar ağacı/budama/çapraz doğrulama; Ders 5: kNN ve Naive Bayes; Ders 6: regresyon, MAE/RMSE/R² ve artıklar; Ders 7: topluluk yöntemleri ve sınıflandırma ölçütleri. Random Forest ve Gradient Boosting'in regresyon sürümleri fiyat hedefine uyarlanmıştır.
Veri toplama tarihi/araç kimliği bilinmediği için zaman veya aynı araç gruplarına göre ayrım doğrulanamaz. Kayıtların bağımsızlığı ve piyasa temsiliyeti garanti edilmez. Tahminler ticari ekspertiz değildir.
Önceki EDA tüm veri üzerinde yapılmıştı; test böylece bütünüyle görülmemiş bir araştırma seti değildir. Beş algoritmalı ilk sürümün test sonuçları görüldükten sonra SVR, log hedef ve geniş aralıklar eklendi; bu ayarların seçimi yalnız eğitim CV ile yapıldı, ancak test seti artık tamamen el değmemiş sayılmaz. Daha güçlü genelleme kanıtı için yeni bağımsız veri gerekir.
Kaynak CSV'ler değiştirilmedi. Modeller data/models, karşılaştırmalar reports/models altında. Tekrar çalıştırma bu yeni çıktıları yeniden üretir.
