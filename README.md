# Analisis Sentimen MBG

Tugas kelompok mata kuliah Analisis Sentimen - Program MBG & Korupsi Dadan Hindayana

---

## 📥 Clone & Setup

### 1. Clone Repository

```bash
git clone https://github.com/USERNAME/analisis-sentimen-mbg.git
cd analisis-sentimen-mbg
```

### 2. Install Docker

**Windows:**
- Download Docker Desktop → https://dockerdesktop.com
- Install, buka aplikasi, tunggu sampai status "Running"

**Linux (Fedora):**
```bash
sudo dnf install docker-compose
sudo systemctl start docker
sudo systemctl enable docker
```

**Linux (Ubuntu):**
```bash
sudo apt install docker-compose
sudo systemctl start docker
sudo systemctl enable docker
```

---

## 🚀 Jalankan Aplikasi

```bash
# Build Docker image (pertama kali aja)
sudo docker-compose build

# Jalankan Streamlit
sudo docker-compose up
```

Buka browser → **http://localhost:8501**

---

## 📖 Cara Pakai

### 1. Upload Data
- Klik **Upload Data**
- Upload file CSV dengan kolom `content` atau `text`
- Contoh: data tweet yang sudah dikumpulkan

### 2. Preprocessing
- Klik **Preprocessing**
- Pilih kolom teks
- Klik **Jalankan Preprocessing**

### 3. Pelabelan
- Klik **Pelabelan**
- Pilih metode (otomatis/manual)
- Klik **Jalankan Pelabelan Otomatis**

### 4. Feature Extraction
- Klik **Feature Extraction**
- Atur parameter (TF-IDF, max features, dll)
- Klik **Ekstrak Fitur**

### 5. Training KNN
- Klik **Training KNN**
- Atur nilai K
- Klik **Train Model**

### 6. Evaluasi
- Klik **Evaluasi Model**
- Lihat accuracy, precision, recall, F1-score
- Lihat confusion matrix

---

## 🔧 Troubleshooting

### Error: "permission denied"
```bash
sudo docker-compose up
```

### Error: "port already in use"
```bash
# Edit docker-compose.yml, ubah:
#   ports:
#     - "8502:8501"
# Lalu jalankan lagi
```

### Error: "docker not running"
```bash
# Start Docker service
sudo systemctl start docker
```

---

## 📁 Struktur Folder

```
├── src/               # Kode Python (crawling, preprocessing, model, dll)
├── app/               # Web interface Streamlit
├── data/raw/          # Upload data CSV di sini
├── data/processed/    # Data hasil preprocessing
├── Dockerfile         # Konfigurasi Docker
├── docker-compose.yml # Konfigurasi Docker Compose
└── requirements.txt   # Daftar library Python
```

---

## 👥 Tim Pengembang

| Person | Tugas |
|--------|-------|
| 1 | Crawling & Pelabelan |
| 2 | Preprocessing & Feature Extraction |
| 3 | Model KNN & Evaluasi & UI |

---

## 💡 Tips

1. **Share data via Google Drive** jika file CSV-nya besar
2. **Commit & push** setiap selesai fitur agar tim lain bisa pull
3. **Jangan push** folder `data/raw/` yang besar ke GitHub
4. **Buka Docker Desktop** sebelum jalankan aplikasi (Windows)

---

*Powered by Streamlit & Docker*
