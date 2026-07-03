
"""
Modul KNN Model
Person 3: Model KNN + Evaluasi

Implementasi K-Nearest Neighbors untuk analisis sentimen.
"""

import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
import joblib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SentimentKNN:
    """
    Klasifikasi Sentimen menggunakan K-Nearest Neighbors.
    """

    def __init__(self, n_neighbors=5, **kwargs):
        """
        Inisialisasi model KNN.

        Args:
            n_neighbors: Jumlah neighbors (k)
            **kwargs: Parameter tambahan untuk KNeighborsClassifier
        """
        self.n_neighbors = n_neighbors
        self.model = KNeighborsClassifier(
            n_neighbors=n_neighbors,
            weights='distance',  # Bobot berdasarkan jarak
            metric='cosine',      # Cosine similarity untuk text
            **kwargs
        )
        self.best_k = n_neighbors
        self.is_trained = False
        self.classes_ = None

    def train(
        self,
        X_train,
        y_train,
        tune_k=True,
        k_range=None,
        cv=5
    ):
        """
        Train model KNN.

        Args:
            X_train: Feature matrix training
            y_train: Label training
            tune_k: Apakah tune hyperparameter k?
            k_range: Range nilai k yang akan diuji
            cv: Cross-validation folds

        Returns:
            Dict dengan hasil training
        """
        logger.info("Memulai training KNN...")

        if tune_k:
            logger.info("Tuning hyperparameter k...")
            k_range = k_range or range(3, 21, 2)  # 3, 5, 7, ..., 19

            best_score = 0
            best_k = self.n_neighbors

            for k in k_range:
                model_temp = KNeighborsClassifier(
                    n_neighbors=k,
                    weights='distance',
                    metric='cosine'
                )
                scores = cross_val_score(model_temp, X_train, y_train, cv=cv)
                mean_score = scores.mean()

                logger.info(f"k={k}: CV Accuracy = {mean_score:.4f} (+/- {scores.std():.4f})")

                if mean_score > best_score:
                    best_score = mean_score
                    best_k = k

            logger.info(f"Best k: {best_k} dengan accuracy: {best_score:.4f}")

            self.best_k = best_k
            self.model = KNeighborsClassifier(
                n_neighbors=best_k,
                weights='distance',
                metric='cosine'
            )

        # Train final model
        logger.info("Training final model...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        self.classes_ = self.model.classes_

        # Training accuracy
        train_score = self.model.score(X_train, y_train)
        logger.info(f"Training accuracy: {train_score:.4f}")

        return {
            'best_k': self.best_k,
            'train_accuracy': train_score,
            'cv_accuracy': best_score if tune_k else None
        }

    def predict(self, X):
        """
        Prediksi label untuk data baru.

        Args:
            X: Feature matrix

        Returns:
            Array prediksi label
        """
        if not self.is_trained:
            raise ValueError("Model belum ditrain! Panggil train() dulu.")

        return self.model.predict(X)

    def predict_proba(self, X):
        """
        Prediksi probabilitas untuk setiap kelas.

        Args:
            X: Feature matrix

        Returns:
            Array probabilitas
        """
        if not self.is_trained:
            raise ValueError("Model belum ditrain! Panggil train() dulu.")

        return self.model.predict_proba(X)

    def find_neighbors(self, X, n_neighbors=5):
        """
        Find nearest neighbors untuk data baru.
        Berguna untuk analisis "kenapa prediksi ini negatif/positif?"

        Args:
            X: Feature matrix
            n_neighbors: Jumlah neighbors

        Returns:
            Tuple of (distances, indices)
        """
        if not self.is_trained:
            raise ValueError("Model belum ditrain! Panggil train() dulu.")

        return self.model.kneighbors(X, n_neighbors=n_neighbors)

    def save(self, filepath):
        """
        Simpan model ke file.

        Args:
            filepath: Path untuk menyimpan model
        """
        joblib.dump({
            'model': self.model,
            'best_k': self.best_k,
            'is_trained': self.is_trained,
            'classes_': self.classes_
        }, filepath)
        logger.info(f"Model disimpan ke: {filepath}")

    @classmethod
    def load(cls, filepath):
        """
        Load model dari file.

        Args:
            filepath: Path file model

        Returns:
            SentimentKNN object
        """
        data = joblib.load(filepath)
        obj = cls(n_neighbors=data['best_k'])
        obj.model = data['model']
        obj.is_trained = data['is_trained']
        obj.classes_ = data['classes_']
        logger.info(f"Model di-load dari: {filepath}")
        return obj


def grid_search_knn(
    X_train,
    y_train,
    param_grid=None,
    cv=5
):
    """
    Grid search untuk KNN dengan parameter lebih lengkap.

    Args:
        X_train: Feature matrix
        y_train: Label
        param_grid: Dictionary parameter grid
        cv: Cross-validation folds

    Returns:
        Tuple of (best_params, best_score, grid_result)
    """
    if param_grid is None:
        param_grid = {
            'n_neighbors': [3, 5, 7, 9, 11, 15],
            'weights': ['uniform', 'distance'],
            'metric': ['cosine', 'euclidean', 'manhattan']
        }

    logger.info("Memulai Grid Search...")
    logger.info(f"Parameter grid: {param_grid}")

    model = KNeighborsClassifier()
    grid_search = GridSearchCV(
        model,
        param_grid,
        cv=cv,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    logger.info(f"Best parameters: {grid_search.best_params_}")
    logger.info(f"Best CV score: {grid_search.best_score_:.4f}")

    return grid_search.best_params_, grid_search.best_score_, grid_search


if __name__ == "__main__":
    # Test KNN
    from sklearn.datasets import make_classification

    print("=== Test KNN Model ===\n")

    # Generate sample data
    X, y = make_classification(
        n_samples=100,
        n_features=20,
        n_classes=3,
        n_informative=10,
        random_state=42
    )

    # Split
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train
    knn = SentimentKNN(n_neighbors=5)
    result = knn.train(X_train, y_train, tune_k=True, cv=3)

    print(f"\nTraining result: {result}")

    # Predict
    y_pred = knn.predict(X_test)
    accuracy = (y_pred == y_test).mean()
    print(f"Test accuracy: {accuracy:.4f}")
