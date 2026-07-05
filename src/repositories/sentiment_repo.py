"""
Sentiment Repository
Mengelola operasi CRUD untuk table sentimen
"""

import pandas as pd
from .database import DatabaseRepository, get_connection


class SentimentRepository:
    """Repository untuk table sentimen."""

    def get_all(self) -> pd.DataFrame:
        """Ambil semua data sentimen dengan join preprocessing."""
        conn = get_connection()
        if conn is None:
            return pd.DataFrame()

        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT s.*, p.data_bersih, p.data_mentah
                FROM sentimen s
                JOIN preprocessing p ON s.preprocessing_id = p.id
            """)
            rows = cursor.fetchall()
            columns = [desc[0] for desc in cursor.description]
            cursor.close()
            conn.close()
            return pd.DataFrame(rows, columns=columns)
        except:
            conn.close()
            return pd.DataFrame()

    def get_distribution(self) -> dict:
        """Ambil distribusi sentimen."""
        db = DatabaseRepository()
        results = db.execute(
            "SELECT kategori, COUNT(*) FROM sentimen GROUP BY kategori"
        )
        return {r[0]: r[1] for r in results}

    def get_samples(self, kategori: str, limit: int = 3) -> list:
        """Ambil sample tweet per kategori."""
        conn = get_connection()
        if conn is None:
            return []

        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT p.data_bersih, s.confidence, s.metode
                FROM sentimen s
                JOIN preprocessing p ON s.preprocessing_id = p.id
                WHERE s.kategori = %s
                LIMIT %s
            """, (kategori, limit))
            results = cursor.fetchall()
            cursor.close()
            conn.close()
            return results
        except:
            conn.close()
            return []

    def insert_batch(self, data, method: str = 'lexicon') -> bool:
        """Insert batch data sentimen."""
        if isinstance(data, pd.DataFrame):
            data = data.to_dict(orient='records')

        if method == 'rule':
            method = 'rule_based'

        conn = get_connection()
        if conn is None:
            return False

        try:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM sentimen")

            batch = []
            for row in data:
                if 'sentiment' in row and pd.notna(row['sentiment']):
                    confidence = row.get('confidence', 1.0) if 'confidence' in row else 1.0
                    batch.append((
                        int(row['id']),
                        row['sentiment'],
                        method,
                        float(confidence) if pd.notna(confidence) else 1.0
                    ))

            if batch:
                cursor.executemany("""
                    INSERT INTO sentimen (preprocessing_id, kategori, metode, confidence)
                    VALUES (%s, %s, %s, %s)
                """, batch)
                conn.commit()

            cursor.close()
            conn.close()
            return True
        except Exception:
            import traceback
            traceback.print_exc()
            if conn:
                conn.close()
            return False

    def count(self) -> int:
        """Hitung total data."""
        db = DatabaseRepository()
        results = db.execute("SELECT COUNT(*) FROM sentimen")
        return results[0][0] if results else 0

    def truncate(self) -> bool:
        """Hapus semua data."""
        db = DatabaseRepository()
        return db.execute_write("DELETE FROM sentimen")
