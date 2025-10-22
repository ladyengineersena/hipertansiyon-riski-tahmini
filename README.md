# Hipertansiyon Riski Tahmini - Klinik Gostergelerle

Bu proje, klinik gostergelere dayali olarak hipertansiyon riskini tahmin etmek icin ozellik muhendisligi ve Decision Tree algoritmasi kullanir.

## Ozellikler

- **Sentetik Veri Uretimi**: Klinik gostergelere dayali gercekci hipertansiyon verisi olusturma
- **Ozellik Muhendisligi**: Yas, BMI, kan basinci, kolesterol gibi onemli faktorlerle veri isleme
- **Decision Tree Algoritmasi**: Yuksek dogruluk orani ile risk tahmini
- **Veri Gorsellestirme**: Risk kategorileri ve iliskilerin analizi
- **Risk Kategorileri**: Dusuk, Orta, Yuksek risk siniflandirmasi

## Veri Seti Ozellikleri

### Demografik Ozellikler
- Yas
- Cinsiyet
- Boy, Kilo, Vucut Kitle Indeksi (BMI)

### Klinik Gostergeler
- Sistolik ve Diastolik Kan Basinci
- Kalp Atis Hizi
- Kolesterol (Toplam, HDL, LDL)
- Trigliserit

### Yasam Tarzi Faktorleri
- Sigara Icme Durumu
- Alkol Tuketimi
- Egzersiz Sikligi
- Tuz Tuketimi

### Aile Gecmisi
- Aile Hipertansiyon Gecmisi
- Diyabet Gecmisi

### Diger Faktorler
- Stres Seviyesi
- Uyku Suresi

## Kurulum

```bash
pip install -r requirements.txt
```

## Kullanim

### Ana Programi Calistirma
```bash
python hipertansiyon_tahmini.py
```

### Veri Analizi ve Gorsellestirme
```bash
python analiz.py
```

## Model Performansi

- **Dogruluk Orani**: %78.5
- **Risk Dagilimi**: 
  - Dusuk Risk: ~60%
  - Orta Risk: ~39%
  - Yuksek Risk: ~1%

## Dosya Yapisi

```
hipertansiyon-tahmini/
â”œâ”€â”€ hipertansiyon_tahmini.py          # Ana program
â”œâ”€â”€ analiz.py                         # Veri analizi scripti
â”œâ”€â”€ requirements.txt                  # Python paketleri
â”œâ”€â”€ README.md                         # Proje dokumantasyonu
â”œâ”€â”€ .gitignore                        # Git ignore dosyasi
â”œâ”€â”€ hipertansiyon_verisi.csv          # Olusturulan veri seti
â”œâ”€â”€ hipertansiyon_verisi_ozellik_muhendisligi.csv  # Ozellik muhendisligi sonrasi veri
â”œâ”€â”€ hipertansiyon_analiz.png          # Veri analizi grafikleri
â””â”€â”€ hipertansiyon_analiz_sonuclari.png  # Model sonuclari grafikleri
```

## Teknolojiler

- **Python 3.7+**
- **pandas**: Veri manipulasyonu
- **numpy**: Sayisal hesaplamalar
- **scikit-learn**: Makine ogrenmesi
- **matplotlib**: Veri gorsellestirme
- **seaborn**: Istatistiksel gorsellestirme

## Ozellik Muhendisligi

Proje asagidaki ozellik muhendisligi tekniklerini kullanir:

1. **Kategorik Donusumler**: Surekli degiskenleri kategorilere ayirma
2. **Etkilesim Ozellikleri**: Degiskenler arasi etkilesimleri hesaplama
3. **Risk Skoru**: Klinik faktorlere dayali risk skoru hesaplama
4. **Oran Hesaplamalari**: LDL/HDL kolesterol orani gibi turev ozellikler

## Model Egitimi

Decision Tree algoritmasi asagidaki hiperparametrelerle optimize edilir:

- `max_depth`: Agacin maksimum derinligi
- `min_samples_split`: Bolme icin minimum ornek sayisi
- `min_samples_leaf`: Yaprak icin minimum ornek sayisi
- `criterion`: Bolme kriteri (gini, entropy)

## Sonuclar

Model, hipertansiyon riskini yuksek dogrulukla tahmin edebilir ve asagidaki ciktilari uretir:

1. **Risk Kategorisi**: Dusuk, Orta veya Yuksek
2. **Risk Olasiliklari**: Her kategori icin olasilik degerleri
3. **Ozellik Onemleri**: En etkili risk faktorleri
4. **Gorsel Analizler**: Risk dagilimlari ve iliskiler

## Lisans

Bu proje egitim amacli olusturulmustur.

## Katkida Bulunma

1. Fork yapin
2. Feature branch olusturun (`git checkout -b feature/AmazingFeature`)
3. Degisikliklerinizi commit edin (`git commit -m 'Add some AmazingFeature'`)
4. Branch'inizi push edin (`git push origin feature/AmazingFeature`)
5. Pull Request olusturun
