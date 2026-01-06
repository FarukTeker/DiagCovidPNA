# DiagCovidPNA Projesini Nasıl Çalıştırırım?

## 🚀 Hızlı Başlangıç

### 1. Virtual Environment Oluştur

```bash
cd "/Users/omerfarukteker/Desktop/3.Sınıf 1.Dönem/391 Image/Final Project"

# Virtual environment oluştur
python3 -m venv venv

# Aktif et
source venv/bin/activate
```

### 2. Gerekli Paketleri Yükle

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Projeyi Çalıştır

#### Seçenek A: Tüm Pipeline'ı Çalıştır (Önerilen)

```bash
python3 main.py --mode all
```

Bu komut:
- ✅ 4-sınıf modeli eğitir
- ✅ Hybrid modeli (3-sınıf + 2-sınıf) eğitir
- ✅ Tüm modelleri değerlendirir
- ✅ Tablo 5 ve 6'yı oluşturur
- ✅ Figür 11, 13, 14'ü oluşturur

#### Seçenek B: Sadece Raporu Yeniden Oluştur

Eğer modeller zaten eğitilmişse (outputs/models/ klasöründe varsa):

```bash
python3 create_final_submission_html.py
```

Bu komut:
- ✅ Mevcut sonuçları kullanarak HTML raporu oluşturur
- ✅ `Final_Submission_Report.html` dosyasını günceller

### 4. Raporu Görüntüle

```bash
# Mac'te varsayılan tarayıcıda aç
open Final_Submission_Report.html
```

---

## 📋 Adım Adım Eğitim (İsteğe Bağlı)

### 1. Sadece 4-Sınıf Modeli Eğit

```bash
python3 main.py --mode train_4class
```

**Süre:** ~2-4 saat (GPU ile)  
**Çıktı:** `outputs/models/diagcovidpna_4class_best.h5`

### 2. Sadece Hybrid Modeli Eğit

```bash
python3 main.py --mode train_hybrid
```

**Süre:** ~3-5 saat (GPU ile)  
**Çıktı:** 
- `outputs/models/diagcovidpna_3class_best.h5`
- `outputs/models/diagcovidpna_2class_best.h5`

### 3. Modelleri Değerlendir

```bash
python3 main.py --mode evaluate
```

**Çıktı:**
- `outputs/tables/table_5_4class_results.csv`
- `outputs/tables/table_6_hybrid_results.csv`

### 4. Grad-CAM Görselleştirmeleri Oluştur

```bash
python3 main.py --mode gradcam
```

**Çıktı:** `outputs/gradcam/Figure_14_GradCAM.png`

---

## 🔧 Sorun Giderme

### Python bulunamadı hatası

```bash
# python3 yerine python kullanın
python main.py --mode all
```

### ModuleNotFoundError

```bash
# Virtual environment'ı aktif ettiğinizden emin olun
source venv/bin/activate

# Paketleri yeniden yükleyin
pip install -r requirements.txt
```

### GPU kullanmak istiyorum

```bash
# TensorFlow GPU versiyonunu yükleyin (Mac M1/M2 için)
pip install tensorflow-macos tensorflow-metal
```

### Eğitim çok yavaş

```bash
# Batch size'ı küçültün
python3 main.py --mode train_4class --batch_size 16

# Veya Google Colab kullanın (GPU ile ücretsiz)
```

---

## 📁 Önemli Dosyalar

| Dosya | Açıklama |
|-------|----------|
| `Final_Submission_Report.html` | Ana rapor (teslim edilecek) |
| `main.py` | Ana eğitim scripti |
| `create_final_submission_html.py` | Rapor oluşturucu |
| `outputs/models/` | Eğitilmiş modeller |
| `outputs/plots/` | Grafikler (Figure 11, 13, 14) |
| `outputs/tables/` | Sonuç tabloları (Table 5, 6) |

---

## ✅ Teslim İçin Kontrol Listesi

- [ ] `Final_Submission_Report.html` oluşturuldu
- [ ] Rapor tarayıcıda düzgün görüntüleniyor
- [ ] Tüm figürler (11, 13, 14) mevcut
- [ ] Tüm tablolar (5, 6) mevcut
- [ ] 3 model dosyası mevcut (4-class, 3-class, 2-class)

---

## 💡 İpuçları

1. **Modeller zaten eğitilmiş** - Sadece raporu yeniden oluşturmak için `create_final_submission_html.py` kullanın
2. **Hızlı test** - Küçük epoch sayısı ile test edin: `--epochs 5`
3. **Sonuçları kaydet** - `outputs/` klasörünü yedekleyin
4. **Virtual environment** - Her zaman aktif edin: `source venv/bin/activate`

---

**Son Güncelleme:** 4 Ocak 2026  
**Teslim Tarihi:** 7 Ocak 2025
