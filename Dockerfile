# Dockerfile untuk Analisis Sentimen MBG
# Base image: Python 3.11 slim

FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (untuk caching layer)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Download NLTK data
RUN python -c "import nltk; nltk.download('punkt_tab'); nltk.download('stopwords')"

# Copy source code
COPY src/ ./src/
COPY app/ ./app/
COPY data/ ./data/

# Expose port untuk Streamlit
EXPOSE 8501

# Environment variables
ENV PYTHONUNBUFFERED=1
ENV STREAMLIT_SERVER_HEADLESS=true

# Jalankan Streamlit
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address", "0.0.0.0"]
