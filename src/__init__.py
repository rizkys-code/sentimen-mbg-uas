# src/__init__.py
"""
Modul Analisis Sentimen MBG
Topik: Korupsi Dadan Hindayana (Kepala BGN)
Algoritma: K-Nearest Neighbors (KNN)
"""

__version__ = "1.0.0"
__author__ = "Tim Analisis Sentimen"

from . import preprocessing
from . import labeling
from . import resampling
from . import feature_extraction
from . import knn_model
from . import evaluation

__all__ = [
    "preprocessing",
    "labeling",
    "resampling",
    "feature_extraction",
    "knn_model",
    "evaluation",
]
