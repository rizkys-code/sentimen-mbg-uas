
import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src import preprocessing, labeling

# Load dataset
df = pd.read_csv('DatasetMBG.csv')
print(f"Loaded dataset with {len(df)} rows")
print("Columns:", df.columns.tolist())

# Check which column has the text
text_col = None
for col in df.columns:
    if 'text' in col.lower() or 'content' in col.lower() or 'tweet' in col.lower():
        text_col = col
        break
if not text_col:
    text_col = df.columns[0]  # fallback
print(f"Using text column: {text_col}")

# Preprocess
df_processed = preprocessing.preprocess_dataframe(df, text_column=text_col)
df_processed = preprocessing.add_word_count(df_processed)

# Label
df_labeled = labeling.label_dataframe(df_processed, text_column='clean_text')

# Show distribution
print("\n=== Label Distribution ===")
print(df_labeled['sentiment'].value_counts())
print("\n=== Sample Labeled Data ===")
print(df_labeled[[text_col, 'clean_text', 'sentiment']].head(20))

# Save labeled data
df_labeled.to_csv('data/processed/labeled_dataset.csv', index=False)
print("\nSaved labeled data to data/processed/labeled_dataset.csv")
