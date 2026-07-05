"""
Database Repository
Mengelola koneksi dan query ke MySQL
"""

# pyrefly: ignore [missing-import]
import mysql.connector
from typing import Optional

# Database configuration
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': '',
    'database': 'db_mbg'
}


def get_connection():
    """Buat koneksi ke database MySQL."""
    try:
        return mysql.connector.connect(**DB_CONFIG)
    except Exception:
        return None


class DatabaseRepository:
    """Repository untuk operasi database umum."""

    def __init__(self):
        self.conn = get_connection()

    def execute(self, query: str, params: tuple = None):
        """Execute query dan return results."""
        if self.conn is None:
            return []
        cursor = self.conn.cursor()
        cursor.execute(query, params or ())
        results = cursor.fetchall()
        cursor.close()
        return results

    def execute_write(self, query: str, params: tuple = None):
        """Execute INSERT/UPDATE/DELETE."""
        if self.conn is None:
            return False
        cursor = self.conn.cursor()
        cursor.execute(query, params or ())
        self.conn.commit()
        cursor.close()
        return True

    def execute_many(self, query: str, data: list):
        """Execute batch insert."""
        if self.conn is None:
            return False
        cursor = self.conn.cursor()
        cursor.executemany(query, data)
        self.conn.commit()
        cursor.close()
        return True

    def truncate_table(self, table: str):
        """Truncate table dengan handle foreign key."""
        if self.conn is None:
            return False
        cursor = self.conn.cursor()
        cursor.execute("SET FOREIGN_KEY_CHECKS = 0")
        cursor.execute(f"TRUNCATE TABLE {table}")
        cursor.execute("SET FOREIGN_KEY_CHECKS = 1")
        self.conn.commit()
        cursor.close()
        return True

    def close(self):
        """Tutup koneksi."""
        if self.conn:
            self.conn.close()
