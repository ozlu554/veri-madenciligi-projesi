# Algoritma ve Performans Karşılaştırması

## Problem ve yöntem
Hedef araç fiyatıdır. Beş regresyon ailesi ve medyan başlangıç yöntemi karşılaştırıldı. Lineer modelin log1p hedefli sürümü ek bir dönüşüm deneyidir.
Önceden ayrılmış 3.207 eğitim / 802 test kaydı aynen korundu. Eğitimde 5 katlı KFold (shuffle=True, seed=42) uygulandı.
Her CV katında doldurma/kodlama/ölçekleme yeniden yalnızca o katın eğitiminde öğrenildi. Hazır X_train matrisiyle CV yapılmadı.
Parametre ızgaraları kodda sabittir. Model/parametre seçimi ortalama doğrulama MAE'sine göre yapıldı. Test sonuçları ancak seçim dondurulduktan sonra üretildi; modellerin test sıralaması seçim amacıyla kullanılmadı.

## Sonuçlar
```text
                       model    cv_MAE  cv_MAE_std  test_MAE  test_RMSE  test_R2
           Gradient Boosting 10327.264    1437.137 17306.181 133734.246    0.125
               Random Forest 10448.245    1658.100 16986.067 129999.145    0.173
               kNN Regresyon 10847.797    1277.114 18243.771 129734.821    0.177
Lineer Regresyon (log hedef) 11526.364    1462.639 19438.542 137575.457    0.074
             Regresyon Ağacı 13669.190    1684.977 21033.510 129773.368    0.176
            Lineer Regresyon 15668.163    1210.063 23745.029 137007.213    0.082
            Medyan başlangıç 25641.250    2553.012 32865.970 144218.917   -0.018
```
**Seçilen yöntem: Gradient Boosting.** Seçim CV MAE'sine dayanır; bu veri/bölme/ızgara dışındaki üstünlüğü kanıtlamaz.
MAE ortalama mutlak hata, RMSE büyük hatalara daha duyarlı karekök hata; ikisi hedefin fiyat birimindedir. R² yüzde doğruluk değildir ve negatif olabilir.
CV standart sapması katlar arasındaki değişimi gösterir, güven aralığı değildir. Aynı CV'de çok sayıda aday arasından seçilen skor iyimser olabilir; sabit test nihai değerlendirmedir.

## Eğitim–doğrulama farkı ve yorumlama
Ağaçların eğitim/doğrulama skorları ve derinlik/yaprak parametreleri tree_complexity.csv içindedir; ilk seviyeleri regression_tree.png gösterir.
Ağaçtaki eşikler ön işlenmiş/standartlaştırılmış özelliklere aittir; ham mil/fiyat birimi gibi okunmamalıdır. Bu bir regresyon ağacıdır: Gini/entropi değil hata azalması kullanır.
Negatif lineer fiyat tahminleri kırpılmadı; sayıları karşılaştırma CSV'sinde raporlanır. Uç fiyatlar silinmedi. Log-hedef modelinin skorları tekrar özgün fiyat ölçeğinde hesaplandı; dönüşümün daha iyi olacağı varsayılmadı.

## Ayrı sınıflandırma deneyi
Eğitim fiyat medyanı 31300.00 eşik alındı: 0=eşiğin altı, 1=eşiğe eşit/üstü. Bu yapay bir ders etiketi, gerçek ucuz/pahalı veya lüks araç sınıfı değildir.
Karar ağacı, kNN ve Gaussian Naive Bayes; çoğunluk başlangıç yöntemiyle karşılaştırıldı. Seçim eğitimde 5 katlı StratifiedKFold macro-F1 ile yapıldı.
Fiyat, fiyat grubu ve kayıt numarası girdilere alınmadı. Her katın ön işlemesi kendi eğitiminde öğrenildi. GaussianNB için sayısal/one-hot girdiler kullanıldı; normal dağılım ve koşullu bağımsızlık varsayımları tam karşılanmayabilir.
Karışıklık matrisi, accuracy, macro-F1, sınıf bazlı precision/recall/F1 ve ROC-AUC classification_results.json içindedir. Yeniden örnekleme yapılmadı; sınıf sayıları raporlandı.

## Kaynaklar ve sınırlar
Ders 4: karar ağacı/budama/çapraz doğrulama; Ders 5: kNN ve Naive Bayes; Ders 6: regresyon, MAE/RMSE/R² ve artıklar; Ders 7: topluluk yöntemleri ve sınıflandırma ölçütleri. Random Forest ve Gradient Boosting'in regresyon sürümleri fiyat hedefine uyarlanmıştır.
Veri toplama tarihi/araç kimliği bilinmediği için zaman veya aynı araç gruplarına göre ayrım doğrulanamaz. Kayıtların bağımsızlığı ve piyasa temsiliyeti garanti edilmez. Tahminler ticari ekspertiz değildir.
Önceki EDA tüm veri üzerinde yapılmıştı; test böylece bütünüyle görülmemiş bir araştırma seti değildir. Yeni ayarlar test sonuçlarına göre değiştirilmedi. Daha güçlü genelleme kanıtı için yeni bağımsız veri gerekir.
Kaynak CSV'ler değiştirilmedi. Modeller data/models, karşılaştırmalar reports/models altında. Tekrar çalıştırma bu yeni çıktıları yeniden üretir.

## Büyük test hatasının kaynağı
Kaynak satır 695: gerçek fiyat 2954083.00, tahmin 33576.28. Bu tek kayıt test karesel hatasının %59.46 payına sahip. Eğitimde en yüksek fiyat 749950.00. Kayıt silinmedi ve model test hatasına göre yeniden ayarlanmadı.
