# Clean Architecture - Analisis Sentimen MBG

## Struktur Direktori

```
sentimen-mbg/
├── app/                    # UI Layer (Streamlit)
│   ├── main.py             # Entry point
│   └── pages/              # Halaman Streamlit
│       ├── home.py
│       ├── upload.py
│       ├── preprocessing.py
│       ├── labeling.py
│       ├── resampling.py
│       ├── feature.py
│       ├── training.py
│       ├── evaluation.py
│       ├── hasil.py
│       └── database.py
│
├── src/                     # Business Logic Layer
│   ├── services/            # Use cases
│   │   ├── preprocessing_service.py
│   │   └── labeling_service.py
│   │
│   ├── repositories/        # Data access
│   │   ├── database.py
│   │   ├── preprocessing_repo.py
│   │   └── sentiment_repo.py
│   │
│   ├── entities/            # Domain models
│   │   └── __init__.py
│   │
│   └── *.py                # Core algorithms
│       ├── preprocessing.py
│       ├── labeling.py
│       ├── feature_extraction.py
│       ├── knn_model.py
│       └── evaluation.py
│
└── data/
    ├── raw/
    └── processed/
```

## Clean Architecture Layers

### 1. UI Layer (`app/`)
- Streamlit pages untuk setiap fitur
- Mengelola session state
- Render komponen UI

### 2. Business Logic Layer (`src/services/`)
- Logic untuk preprocessing, labeling, training
- Tidak tahu cara data disimpan
- Menggunakan repository untuk akses data

### 3. Data Layer (`src/repositories/`)
- CRUD operations
- Query ke database MySQL
- Tidak tahu business logic

### 4. Domain (`src/entities/`)
- Model data (Preprocessing, Sentiment)

## Cara Menjalankan

```bash
# Install dependencies
pip install -r requirements.txt

# Jalankan Streamlit
streamlit run app/main.py
```

## Database

Menggunakan MySQL dengan struktur:
- `preprocessing` - Data hasil preprocessing
- `sentimen` - Hasil pelabelan
- `slangword` - Kamus slang
- `stopword` - Daftar stopword
