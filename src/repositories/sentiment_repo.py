"""
Sentiment Repository
Mengelola operasi CRUD untuk table sentimen
"""

import pandas as pd
import logging
from .database import DatabaseRepository, get_connection

logger = logging.getLogger(__name__)


class SentimentRepository:
    """Repository untuk table sentimen."""

    def get_all(self) -> pd.DataFrame:
        """Ambil semua data sentimen dengan join preprocessing."""
        conn = get_connection()
        if conn is None:
            logger.error("Gagal koneksi ke database di get_all()")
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
            logger.info(f"get_all() returned {len(rows)} rows")
            return pd.DataFrame(rows, columns=columns)
        except Exception as e:
            logger.error(f"Error get_all(): {e}")
            conn.close()
            return pd.DataFrame()

    def get_distribution(self) -> dict:
        """Ambil distribusi sentimen."""
        db = DatabaseRepository()
        results = db.execute(
            "SELECT kategori, COUNT(*) FROM sentimen GROUP BY kategori"
        )
        # Handle jika results kosong
        if not results:
            logger.warning("get_distribution() returned empty results")
            return {}
        return {r[0]: r[1] for r in results}

    def get_samples(self, kategori: str, limit: int = 3) -> list:
        """Ambil sample tweet per kategori."""
        conn = get_connection()
        if conn is None:
            logger.error("Gagal koneksi ke database di get_samples()")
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
        except Exception as e:
            logger.error(f"Error get_samples(): {e}")
            conn.close()
            return []

    def insert_batch(self, data, method: str = 'lexicon') -> bool:
        """Insert batch data sentimen."""
        import traceback

        if isinstance(data, pd.DataFrame):
            data = data.to_dict(orient='records')

        if method == 'rule':
            method = 'rule_based'

        logger.info(f"insert_batch() called with {len(data)} records, method={method}")

        conn = get_connection()
        if conn is None:
            logger.error("insert_batch(): Gagal koneksi ke database")
            return False

        try:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM sentimen")

            batch = []
            skipped = 0
            for row in data:
                # Support kedua nama kolom: 'sentiment' atau 'kategori'
                sentiment = row.get('kategori') or row.get('sentiment')
                if sentiment and pd.notna(sentiment):
                    preprocessing_id = int(row.get('id', 0))
                    confidence = row.get('confidence', 1.0) if 'confidence' in row else 1.0
                    batch.append((
                        preprocessing_id,
                        sentiment,
                        method,
                        float(confidence) if pd.notna(confidence) else 1.0
                    ))
                else:
                    skipped += 1

            if skipped > 0:
                logger.warning(f"insert_batch(): Skipped {skipped} rows without sentiment")

            if batch:
                cursor.executemany("""
                    INSERT INTO sentimen (preprocessing_id, kategori, metode, confidence)
                    VALUES (%s, %s, %s, %s)
                """, batch)
                conn.commit()
                logger.info(f"insert_batch(): Successfully inserted {len(batch)} records")
            else:
                logger.warning("insert_batch(): No valid records to insert")

            cursor.close()
            conn.close()
            return True
        except Exception as e:
            logger.error(f"insert_batch() error: {e}")
            logger.debug(traceback.format_exc())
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
