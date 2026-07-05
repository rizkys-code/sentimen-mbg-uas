"""
Preprocessing Repository
Mengelola operasi CRUD untuk table preprocessing
"""

import pandas as pd
from .database import DatabaseRepository, get_connection


class PreprocessingRepository:
    """Repository untuk table preprocessing."""

    def get_all(self) -> pd.DataFrame:
        """Ambil semua data dari table preprocessing."""
        conn = get_connection()
        if conn is None:
            return pd.DataFrame()

        try:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM preprocessing ORDER BY id")
            rows = cursor.fetchall()
            columns = [desc[0] for desc in cursor.description]
            cursor.close()
            conn.close()
            return pd.DataFrame(rows, columns=columns)
        except:
            conn.close()
            return pd.DataFrame()

    def get_by_id(self, id: int) -> dict:
        """Ambil satu data berdasarkan ID."""
        db = DatabaseRepository()
        results = db.execute(
            "SELECT * FROM preprocessing WHERE id = %s", (id,)
        )
        return results[0] if results else None

    def insert_batch(self, data: list) -> bool:
        """Insert batch data ke preprocessing."""
        conn = get_connection()
        if conn is None:
            return False

        try:
            cursor = conn.cursor()

            # Disable FK check untuk truncate
            cursor.execute("SET FOREIGN_KEY_CHECKS = 0")
            cursor.execute("TRUNCATE TABLE sentimen")
            cursor.execute("TRUNCATE TABLE preprocessing")
            cursor.execute("SET FOREIGN_KEY_CHECKS = 1")

            cursor.executemany("""
                INSERT INTO preprocessing (
                    data_mentah, cf, cleansing, slangword, rsimbol,
                    tokenisasi, hasil_stopword, stemming, data_bersih, word_count
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, data)

            conn.commit()
            cursor.close()
            conn.close()
            return True
        except Exception as e:
            if conn:
                conn.close()
            return False

    def count(self) -> int:
        """Hitung total data."""
        db = DatabaseRepository()
        results = db.execute("SELECT COUNT(*) FROM preprocessing")
        return results[0][0] if results else 0

    def truncate(self) -> bool:
        """Hapus semua data."""
        db = DatabaseRepository()
        return db.truncate_table('preprocessing')
