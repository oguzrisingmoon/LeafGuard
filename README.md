# LeafGuard: Yaprak Hastalığı Tespiti ve Sınıflandırma

**Dersler:** YZM309 (Görüntü İşleme) & YZM303 (Makine Öğrenmesi) — Ortak Proje  
**Öğrenci:** Oğuz Doğanay (230212005)  
**Danışman:** Dr. Öğr. Üyesi Ramin ABBASZADİ  
**Üniversite:** OSTİM Teknik Üniversitesi · Mühendislik Fakültesi  
**Tarih:** 31 Aralık 2026  
**GitHub:** https://github.com/oguzrisingmoon

## Proje Özeti
Bu proje, bitki yaprağı görüntülerinden görüntü işleme yöntemleriyle anlamlı öznitelikler çıkarıp klasik makine öğrenmesi algoritmalarıyla hastalık sınıflandırması yapar.

- **Görüntü İşleme (Gİ):** 256×256 yeniden boyutlandırma, HSV renk uzayında segmentasyon, morfolojik gürültü temizleme (yedek: Otsu eşikleme), 37 boyutlu öznitelik vektörü (24 HSV renk histogramı + 5 GLCM doku özelliği + 7 Hu momenti + 1 lezyon alanı oranı).
- **Makine Öğrenmesi (MÖ):** `StandardScaler` ölçekleme ve 4 modelin karşılaştırılması (KNN, Lojistik Regresyon, SVM-RBF, Random Forest).

## Deneysel Sonuçlar (PlantVillage — Patates Alt Kümesi)
Toplam **752 görüntü** (`Potato___Early_blight`: 300, `Potato___Late_blight`: 300, `Potato___healthy`: 152), **%80 eğitim / %20 test** (151 test örneği):

| Model | Doğruluk (%) | Ağırlıklı F1 (%) | Süre |
| :--- | :---: | :---: | :---: |
| KNN (k=5, L2) | %91,39 | %91,37 | 0,13 sn |
| Random Forest | %93,38 | %93,37 | 0,33 sn |
| Lojistik Regresyon | %94,04 | %94,07 | 0,02 sn |
| **SVM (RBF)** | **%95,36** | **%95,36** | **0,05 sn** |

## Kurulum ve Çalıştırma
```bash
pip install -r requirements.txt
```
1. Kaggle'dan **PlantVillage** veri setini indirin ve şu 3 klasörü `data/` altına koyun:
   - `data/Potato___Early_blight/`
   - `data/Potato___Late_blight/`
   - `data/Potato___healthy/`
2. Modeli eğitip grafikleri üretin:
   ```bash
   python3 train_model.py
   ```
3. Canlı Streamlit web arayüzünü başlatın:
   ```bash
   python3 -m streamlit run app.py
   ```

## Dosya Yapısı
- `feature_extraction.py` — HSV segmentasyon ve 37 boyutlu öznitelik çıkarımı
- `train_model.py` — Model eğitimi, değerlendirme, `model_comparison.png` ve `confusion_matrix.png`
- `app.py` — Fotoğraf yükleme ve kamera destekli Streamlit arayüzü
- `requirements.txt` — Gerekli Python paketleri
- `.gitignore` — Büyük veri ve geçici dosyaları hariç tutar
