"""
Labeling Service
Business logic untuk pelabelan sentimen
"""

import pandas as pd
from ..repositories import SentimentRepository


class LabelingService:
    """Service untuk pelabelan sentimen."""

    def __init__(self):
        self.repo = SentimentRepository()

    def label_dataframe(self, df: pd.DataFrame, method: str = 'lexicon') -> pd.DataFrame:
        """
        Labeli dataframe.

        Args:
            df: DataFrame dengan data preprocess
            method: 'lexicon' atau 'rule'

        Returns:
            DataFrame dengan kolom sentiment
        """
        from src.labeling import label_dataframe_lexicon, label_dataframe_rule_based

        if method == 'rule':
            df_labeled = label_dataframe_rule_based(df)
        else:
            df_labeled = label_dataframe_lexicon(df)

        df_labeled['metode'] = method

        # Save ke database
        self.repo.insert_batch(df_labeled, method=method)

        return df_labeled

    def get_distribution(self) -> dict:
        """Ambil distribusi sentimen dari database."""
        return self.repo.get_distribution()

    def get_samples(self, kategori: str, limit: int = 3) -> list:
        """Ambil sample tweet per kategori."""
        return self.repo.get_samples(kategori, limit)

    def count(self) -> int:
        """Hitung total data."""
        return self.repo.count()
