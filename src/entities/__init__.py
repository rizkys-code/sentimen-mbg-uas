"""
Entities Package
Domain models/entities
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class Preprocessing:
    """Entity untuk preprocessing."""
    id: Optional[int] = None
    data_mentah: str = ""
    cf: str = ""
    cleansing: str = ""
    slangword: str = ""
    rsimbol: str = ""
    tokenisasi: str = ""
    hasil_stopword: str = ""
    stemming: str = ""
    data_bersih: str = ""
    word_count: int = 0


@dataclass
class Sentiment:
    """Entity untuk sentiment."""
    id: Optional[int] = None
    preprocessing_id: int = 0
    kategori: str = ""  # positif, netral, negatif
    metode: str = ""   # manual, rule_based, lexicon
    confidence: float = 1.0
    created_at: Optional[datetime] = None


__all__ = ['Preprocessing', 'Sentiment']
