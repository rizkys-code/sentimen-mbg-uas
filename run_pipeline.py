
"""
Script untuk menjalankan pipeline analisis sentimen MBG dari awal sampai akhir
"""
import pandas as pd
import os
import sys

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src import preprocessing, labeling, resampling, feature_extraction, knn_model, evaluation


def main():
    print("=== ANALISIS SENTIMEN MBG ===")
    print()

    # Step 1: Load data
    print("Step 1: Loading data...")
    df = pd.read_csv('DatasetMBG.csv')
    print(f"Loaded {len(df)} data.")

    # Determine text column
    text_col = None
    for col in df.columns:
        if 'text' in col.lower() or 'content' in col.lower() or 'tweet' in col.lower():
            text_col = col
            break
    if not text_col:
        text_col = df.columns[1]  # Default to second column if not found
    print(f"Using text column: {text_col}")
    print()

    # Step 2: Preprocessing
    print("Step 2: Preprocessing...")
    df_processed = preprocessing.preprocess_dataframe(df, text_column=text_col)
    print(f"Preprocessing complete, {len(df_processed)} valid data.")
    print()

    # Step 3: Labeling
    print("Step 3: Labeling...")
    df_labeled = labeling.label_dataframe(df_processed)
    print("Labeling complete!")
    print("Class distribution:")
    print(df_labeled['sentiment'].value_counts())
    print()

    # Step 4: Resampling (optional)
    print("Step 4: Resampling...")
    # Check if we need to resample
    dist = df_labeled['sentiment'].value_counts()
    max_ratio = dist.max() / dist.min()
    if max_ratio > 2:
        print(f"Class imbalance detected (ratio: {max_ratio:.2f}), applying Random Oversampling...")
        df_resampled = resampling.random_oversample(df_labeled)
    else:
        print("No significant class imbalance, skipping resampling.")
        df_resampled = df_labeled
    print()

    # Step 5: Feature extraction
    print("Step 5: Feature Extraction...")
    X, vectorizer = feature_extraction.extract_features(df_resampled['clean_text'])
    y = df_resampled['sentiment']
    print(f"Feature extraction complete, shape: {X.shape}")
    print()

    # Step 6: Train test split
    print("Step 6: Train test split...")
    X_train, X_test, y_train, y_test = feature_extraction.split_train_test(X, y)
    print(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")
    print()

    # Step 7: Train model
    print("Step 7: Training KNN model...")
    knn = knn_model.SentimentKNN()
    train_result = knn.train(X_train, y_train, tune_k=True)
    print(f"Training complete! Best k: {train_result['best_k']}")
    print()

    # Step 8: Evaluate
    print("Step 8: Evaluating model...")
    y_pred = knn.predict(X_test)
    eval_result = evaluation.evaluate_model(y_test, y_pred, labels=['positif', 'netral', 'negatif'])
    print()
    print("=== Evaluation Results ===")
    print(f"Accuracy: {eval_result['accuracy']:.4f}")
    print(f"Precision: {eval_result['precision']:.4f}")
    print(f"Recall: {eval_result['recall']:.4f}")
    print(f"F1-Score: {eval_result['f1_score']:.4f}")
    print("\nClassification Report:")
    print(eval_result['classification_report'])

    # Save outputs
    os.makedirs('data/processed', exist_ok=True)
    df_resampled.to_csv('data/processed/labeled_resampled.csv', index=False)
    knn.save('data/processed/knn_model.pkl')
    print("\nOutputs saved to data/processed/")


if __name__ == "__main__":
    main()
