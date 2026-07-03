"""
Modul Crawling Data
Person 1: Crawling + Pelabelan

Mendukung crawling dari:
- Twitter/X (via snscrape)
- News websites
- Google News
"""

import snscrape.modules.twitter as sntwitter
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def crawl_twitter(
    keyword: str,
    max_tweets: int = 1000,
    since_days: int = 30,
    lang: str = "id"
) -> pd.DataFrame:
    """
    Crawling tweet berdasarkan keyword.

    Args:
        keyword: Kata kunci pencarian (e.g., "MBG Dadan Hindayana")
        max_tweets: Jumlah maksimal tweet yang diambil
        since_days: Ambil tweet dari berapa hari ke belakang
        lang: Bahasa tweet (id = Indonesia)

    Returns:
        DataFrame dengan kolom: date, username, content, url

    Example:
        >>> df = crawl_twitter("Makan Bergizi Gratis", max_tweets=500)
        >>> df.to_csv("data/raw/tweets_mbg.csv", index=False)
    """
    logger.info(f"Mulai crawling Twitter dengan keyword: {keyword}")

    # Calculate date range
    since_date = (datetime.now() - timedelta(days=since_days)).strftime("%Y-%m-%d")
    until_date = datetime.now().strftime("%Y-%m-%d")

    # Build query
    query = f'{keyword} lang:{lang} since:{since_date} until:{until_date}'

    tweets = []

    try:
        for i, tweet in enumerate(sntwitter.TwitterSearchScraper(query).get_items()):
            if i >= max_tweets:
                break

            tweets.append({
                "date": tweet.date.strftime("%Y-%m-%d %H:%M:%S"),
                "username": tweet.user.username,
                "content": tweet.rawContent,
                "url": tweet.url,
                "reply_count": tweet.replyCount,
                "retweet_count": tweet.retweetCount,
                "like_count": tweet.likeCount,
                "source": tweet.sourceLabel,
            })

            if (i + 1) % 100 == 0:
                logger.info(f"Sudah mengambil {i + 1} tweet...")

    except Exception as e:
        logger.error(f"Error saat crawling: {e}")

    df = pd.DataFrame(tweets)
    logger.info(f"Selesai! Total tweet: {len(df)}")

    return df


def crawl_news(keyword: str, max_articles: int = 100) -> pd.DataFrame:
    """
    Crawling berita dari Google News.

    Args:
        keyword: Kata kunci pencarian
        max_articles: Jumlah maksimal artikel

    Returns:
        DataFrame dengan kolom: title, content, source, url, date
    """
    # TODO: Implementasi crawling news
    pass


def save_to_csv(df: pd.DataFrame, filepath: str) -> None:
    """
    Simpan DataFrame ke CSV.

    Args:
        df: DataFrame yang akan disimpan
        filepath: Path file output
    """
    df.to_csv(filepath, index=False)
    logger.info(f"Data disimpan ke: {filepath}")


if __name__ == "__main__":
    # Contoh penggunaan
    print("=== Crawling Twitter ===")
    print("1. Crawling tweet tentang MBG")
    print("2. Crawling tweet tentang Dadan Hindayana")
    print("3. Crawling tweet tentang Korupsi BGN")

    keyword = input("\nMasukkan keyword: ") or "Makan Bergizi Gratis Dadan Hindayana"
    max_tweets = int(input("Maksimal tweet (default 500): ") or "500")

    df = crawl_twitter(keyword, max_tweets=max_tweets)

    # Simpan
    output_path = f"data/raw/tweets_{keyword[:20].replace(' ', '_')}.csv"
    save_to_csv(df, output_path)

    print(f"\nData berhasil disimpan! Total: {len(df)} tweet")
