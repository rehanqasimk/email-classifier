"""
Configuration file for email phishing classifier.
Centralizes all hyperparameters and settings.
"""

# Dataset configuration
DATASET_PATH = "/Users/rehanqasim/.cache/kagglehub/datasets/naserabdullahalam/phishing-email-dataset/versions/1"

# Data splitting
TEST_SIZE = 0.2
RANDOM_STATE = 42
SHUFFLE = True

# TF-IDF Vectorization parameters
TFIDF_MAX_FEATURES = 10000
TFIDF_NGRAM_RANGE = (1, 2)  # Unigrams and bigrams
TFIDF_MIN_DF = 2  # Minimum document frequency
TFIDF_MAX_DF = 0.95  # Maximum document frequency
TFIDF_STOP_WORDS = 'english'  # Remove common English words

# Model parameters
RANDOM_FOREST_PARAMS = {
    'n_estimators': 100,
    'max_depth': None,
    'min_samples_split': 2,
    'min_samples_leaf': 1,
    'class_weight': 'balanced',  # Handle class imbalance
    'random_state': RANDOM_STATE,
    'n_jobs': -1  # Use all available cores
}

SVM_PARAMS = {
    'kernel': 'linear',
    'C': 1.0,
    'class_weight': 'balanced',
    'random_state': RANDOM_STATE,
    'max_iter': 1000
}

LOGISTIC_REGRESSION_PARAMS = {
    'C': 1.0,
    'class_weight': 'balanced',
    'random_state': RANDOM_STATE,
    'max_iter': 1000,
    'solver': 'lbfgs'
}

# Cross-validation
CV_FOLDS = 5

# Model persistence
MODEL_DIR = "models"
VECTORIZER_FILENAME = "tfidf_vectorizer.joblib"
MODEL_FILENAME = "best_model.joblib"

# Evaluation
EVALUATION_DIR = "evaluations"
CONFUSION_MATRIX_FILENAME = "confusion_matrix.png"
ROC_CURVE_FILENAME = "roc_curve.png"
FEATURE_IMPORTANCE_FILENAME = "feature_importance.png"

