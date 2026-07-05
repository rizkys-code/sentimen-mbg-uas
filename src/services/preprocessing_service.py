"""
Preprocessing Service
Business logic untuk preprocessing
"""

import pandas as pd
from ..repositories import PreprocessingRepository


class PreprocessingService:
    """Service untuk preprocessing."""

    def __init__(self):
        self.repo = PreprocessingRepository()

    def preprocess_dataframe(self, df: pd.DataFrame, text_column: str) -> pd.DataFrame:
        """Preprocess dataframe dan simpan ke database."""
        from src.preprocessing import preprocess_text

        data = []
        for idx, row in df.iterrows():
            result = preprocess_text(str(row[text_column]))
            data.append((
                result['data_mentah'],
                result['cf'],
                result['cleansing'],
                result['slangword'],
                result['rsimbol'],
                result['tokenisasi'],
                result['hasil_stopword'],
                result['stemming'],
                result['data_bersih'],
                result['word_count']
            ))

        # Save to database
        self.repo.insert_batch(data)

        # Return dataframe
        result_df = df.copy()
        result_df['cf'] = [d[1] for d in data]
        result_df['cleansing'] = [d[2] for d in data]
        result_df['slangword'] = [d[3] for d in data]
        result_df['rsimbol'] = [d[4] for d in data]
        result_df['tokenisasi'] = [d[5] for d in data]
        result_df['hasil_stopword'] = [d[6] for d in data]
        result_df['stemming'] = [d[7] for d in data]
        result_df['data_bersih'] = [d[8] for d in data]
        result_df['word_count'] = [d[9] for d in data]

        return result_df

    def load_from_db(self) -> pd.DataFrame:
        """Load data dari database."""
        return self.repo.get_all()

    def count(self) -> int:
        """Hitung total data."""
        return self.repo.count()
