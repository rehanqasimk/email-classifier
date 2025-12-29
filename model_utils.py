"""
Model persistence utilities for email phishing classifier.
Handles saving and loading of trained models and vectorizers.
"""

import joblib
from pathlib import Path
from typing import Tuple, Any
from config import MODEL_DIR, VECTORIZER_FILENAME, MODEL_FILENAME


def save_model(
    model: Any,
    vectorizer: Any,
    model_name: str = "best_model",
    model_dir: str = MODEL_DIR
) -> Tuple[str, str]:
    """
    Save trained model and vectorizer to disk.
    
    Args:
        model: Trained model
        vectorizer: Trained TF-IDF vectorizer
        model_name: Name identifier for the model
        model_dir: Directory to save models
        
    Returns:
        Tuple of (model_path, vectorizer_path)
    """
    model_path = Path(model_dir)
    model_path.mkdir(parents=True, exist_ok=True)
    
    # Save model
    model_file = model_path / f"{model_name}_{MODEL_FILENAME}"
    joblib.dump(model, model_file)
    print(f"Model saved to {model_file}")
    
    # Save vectorizer
    vectorizer_file = model_path / f"{model_name}_{VECTORIZER_FILENAME}"
    joblib.dump(vectorizer, vectorizer_file)
    print(f"Vectorizer saved to {vectorizer_file}")
    
    return str(model_file), str(vectorizer_file)


def load_model(
    model_name: str = "best_model",
    model_dir: str = MODEL_DIR
) -> Tuple[Any, Any]:
    """
    Load trained model and vectorizer from disk.
    
    Args:
        model_name: Name identifier for the model
        model_dir: Directory where models are saved
        
    Returns:
        Tuple of (model, vectorizer)
    """
    model_path = Path(model_dir)
    
    # Load model
    model_file = model_path / f"{model_name}_{MODEL_FILENAME}"
    if not model_file.exists():
        raise FileNotFoundError(f"Model file not found: {model_file}")
    
    model = joblib.load(model_file)
    print(f"Model loaded from {model_file}")
    
    # Load vectorizer
    vectorizer_file = model_path / f"{model_name}_{VECTORIZER_FILENAME}"
    if not vectorizer_file.exists():
        raise FileNotFoundError(f"Vectorizer file not found: {vectorizer_file}")
    
    vectorizer = joblib.load(vectorizer_file)
    print(f"Vectorizer loaded from {vectorizer_file}")
    
    return model, vectorizer


def check_model_exists(
    model_name: str = "best_model",
    model_dir: str = MODEL_DIR
) -> bool:
    """
    Check if a saved model exists.
    
    Args:
        model_name: Name identifier for the model
        model_dir: Directory where models are saved
        
    Returns:
        True if both model and vectorizer exist, False otherwise
    """
    model_path = Path(model_dir)
    model_file = model_path / f"{model_name}_{MODEL_FILENAME}"
    vectorizer_file = model_path / f"{model_name}_{VECTORIZER_FILENAME}"
    
    return model_file.exists() and vectorizer_file.exists()

