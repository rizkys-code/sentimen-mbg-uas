"""
Script untuk insert slang word dan stop word ke Database MySQL
Berdasarkan analisis dari dataset MBG
"""

import mysql.connector

# ============================================================
# KONFIGURASI DATABASE
# ============================================================
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': '',  # Sesuaikan dengan password kamu
    'database': 'db_mbg'
}

def get_connection():
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        return conn
    except mysql.connector.Error as err:
        print(f"❌ Error koneksi database: {err}")
        return None

def insert_slangwords(conn):
    """Insert slang words ke database."""
    print("\n📥 Mengimport slang words ke database...")

    # Slang -> Kata Baku mapping
    SLANG_DATA = [
        ('tidak', 'gak'),
        ('tidak', 'nggak'),
        ('tidak', 'tdk'),
        ('tidak', 'ga'),
        ('tidak', 'g'),
        ('yang', 'yg'),
        ('dengan', 'dgn'),
        ('untuk', 'utk'),
        ('dari', 'dr'),
        ('sudah', 'sdh'),
        ('sudah', 'udh'),
        ('sudah', 'udah'),
        ('belum', 'blm'),
        ('jadi', 'jd'),
        ('sama', 'sm'),
        ('dan', 'dl'),
        ('karena', 'krn'),
        ('tapi', 'tp'),
        ('cuma', 'cm'),
        ('hanya', 'cuma'),
        ('bisa', 'bs'),
        ('bisa', 'bsa'),
        ('banget', 'bgt'),
        ('orang', 'org'),
        ('saja', 'aja'),
        ('saja', 'ajah'),
        ('semua', 'smu'),
        ('semua', 'smua'),
        ('juga', 'jg'),
        ('dapat', 'dapet'),
        ('dapat', 'dpt'),
        ('kalau', 'klo'),
        ('kalau', 'kl'),
        ('kalau', 'klw'),
        ('masih', 'msh'),
        ('seperti', 'sprti'),
        ('seperti', 'spt'),
        ('seperti', 'sp'),
        ('sehingga', 'shg'),
        ('banyak', 'byk'),
        ('dulu', 'dlu'),
        ('semoga', 'smg'),
        ('kenapa', 'knp'),
        ('kayak', 'kyk'),
        ('kayak', 'kya'),
        ('tadi', 'td'),
        ('harus', 'hrs'),
        ('menurut', 'mnrt'),
        ('terus', 'trs'),
        ('terus', 'trus'),
        ('bilang', 'blg'),
        ('tahu', 'tw'),
        ('paling', 'plg'),
        ('pernah', 'prnh'),
        ('sekarang', 'skg'),
        ('sekarang', 'skrg'),
        ('terima kasih', 'trims'),
        ('terima kasih', 'thanks'),
        ('terima kasih', 'thx'),
        ('berapa', 'brp'),
        ('pengen', 'pngn'),
        ('pengen', 'pgn'),
        ('begitu', 'gt'),
        ('begitu', 'gitu'),
        ('begitu', 'bgtu'),
        ('tolong', 'tlg'),
        ('masuk', 'msk'),
        ('sangat', 'sgt'),
    ]

    try:
        cursor = conn.cursor()

        # Clear existing data
        cursor.execute("TRUNCATE TABLE slangword")

        # Insert data
        inserted = 0
        for kata_baku, kata_tidak_baku in SLANG_DATA:
            cursor.execute(
                "INSERT INTO slangword (kata_baku, kata_tidak_baku) VALUES (%s, %s)",
                (kata_baku, kata_tidak_baku)
            )
            inserted += 1

        conn.commit()
        print(f"✅ Berhasil import {inserted} slang words")

        cursor.close()
        return True

    except Exception as e:
        print(f"❌ Error import slang: {e}")
        return False

def insert_stopwords(conn):
    """Insert stop words ke database."""
    print("\n📥 Mengimport stop words ke database...")

    # Stop words bahasa Indonesia (dari analisis dataset)
    STOPWORDS_DATA = [
        # Kata umum bahasa Indonesia
        'yang', 'dan', 'di', 'ke', 'dari', 'dalam', 'ini', 'itu', 'dengan',
        'untuk', 'pada', 'adalah', 'akan', 'sudah', 'telah', 'ada', 'juga',
        'oleh', 'bisa', 'hanya', 'jadi', 'maka', 'jika', 'atau', 'karena',
        'setelah', 'sebelum', 'antara', 'hingga', 'mulai', 'lagi', 'serta',
        'tapi', 'pun', 'lah', 'kan', 'tah', 'deh', 'nih', 'dong',
        'sih', 'lho', 'loh', 'ach', 'tuh', 'ku', 'mu', 'nya', 'kau',
        'saya', 'kami', 'kita', 'mereka', 'anda', 'kamu', 'beliau',
        'secara', 'agar', 'supaya', 'sedang', 'namun', 'bahwa', 'pula',
        'bagi', 'tentang', 'terhadap', 'menurut', 'seperti',
        'melalui', 'guna', 'demi', 'atas', 'bawah', 'samping',
        'sering', 'kerap', 'amat', 'sungguh', 'paling',
        'lebih', 'sangat', 'terlalu', 'begitu', 'demikian',

        # Singkatan informal / slang yang jadi stopword
        'yg', 'dgn', 'utk', 'dlm', 'dr', 'sdh', 'blm', 'jd',
        'sm', 'dl', 'krn', 'tp', 'cm', 'bs', 'bgt', 'org',
        'udh', 'udah', 'aja', 'ajah', 'bbrp', 'bgtu', 'bsa',
        'dpt', 'dapet', 'td', 'jg', 'smua', 'smu', 'trs', 'trus',
        'hrs', 'ppt', 'skrg', 'skg', 'dlu', 'tlg', 'msh', 'sp',
        'sprti', 'byk', 'brp', 'kpn', 'dmn', 'gmn', 'smg', 'mnrt',
        'pngn', 'mw', 'spt', 'shg', 'kyk', 'kya', 'kl', 'klw', 'klo',
        'gt', 'gitu', 'rtl', 'rmh', 'jth', 'lht', 'tmpt', 'msk',
        'knp', 'pgn', 'blg', 'knl', 'tw', 'plg', 'prnh', 'smpt',
        'trma', 'trims', 'thanks', 'thx', 'gcd', 'dq',
    ]

    try:
        cursor = conn.cursor()

        # Clear existing data
        cursor.execute("TRUNCATE TABLE stopword")

        # Insert data
        inserted = 0
        for kata in STOPWORDS_DATA:
            cursor.execute(
                "INSERT INTO stopword (kata, kategori) VALUES (%s, 'custom')",
                (kata,)
            )
            inserted += 1

        conn.commit()
        print(f"✅ Berhasil import {inserted} stop words")

        cursor.close()
        return True

    except Exception as e:
        print(f"❌ Error import stopword: {e}")
        return False

def verify_data(conn):
    """Verifikasi data."""
    print("\n📊 Verifikasi Data:")

    try:
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM slangword")
        slang_count = cursor.fetchone()[0]
        print(f"   slangword: {slang_count} records")

        cursor.execute("SELECT COUNT(*) FROM stopword")
        stopword_count = cursor.fetchone()[0]
        print(f"   stopword : {stopword_count} records")

        # Sample slang
        print("\n📝 Sample Slang Words:")
        cursor.execute("SELECT kata_tidak_baku, kata_baku FROM slangword LIMIT 10")
        for row in cursor.fetchall():
            print(f"   {row[0]:15} → {row[1]}")

        # Sample stopwords
        print("\n📝 Sample Stop Words:")
        cursor.execute("SELECT kata, kategori FROM stopword LIMIT 10")
        for row in cursor.fetchall():
            print(f"   {row[0]:15} ({row[1]})")

        cursor.close()
        return True

    except Exception as e:
        print(f"❌ Error verifikasi: {e}")
        return False

def main():
    print("=" * 70)
    print("📥 IMPORT SLANG & STOP WORDS KE DATABASE")
    print("=" * 70)

    # Koneksi database
    print("\n🔌 Menghubungkan ke database...")
    conn = get_connection()

    if conn is None:
        return

    print("✅ Koneksi berhasil!")

    # Insert slang words
    insert_slangwords(conn)

    # Insert stop words
    insert_stopwords(conn)

    # Verifikasi
    verify_data(conn)

    conn.close()

    print("\n" + "=" * 70)
    print("✅ IMPORT SELESAI!")
    print("=" * 70)

if __name__ == "__main__":
    main()
