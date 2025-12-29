"""
Model training module for email phishing classifier.
Trains multiple models (Random Forest, SVM, Logistic Regression) and compares them.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from typing import Dict, Tuple, Any
from config import (
    RANDOM_FOREST_PARAMS,
    SVM_PARAMS,
    LOGISTIC_REGRESSION_PARAMS,
    CV_FOLDS,
    RANDOM_STATE
)


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: Dict[str, Any] = None
) -> Tuple[RandomForestClassifier, Dict[str, float]]:
    """
    Train a Random Forest classifier.
    
    Args:
        X_train: Training features
        y_train: Training labels
        params: Model parameters (uses config defaults if None)
        
    Returns:
        Tuple of (trained_model, cv_scores_dict)
    """
    if params is None:
        params = RANDOM_FOREST_PARAMS
    
    print("\nTraining Random Forest...")
    model = RandomForestClassifier(**params)
    
    # Cross-validation
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1')
    
    # Train on full training set
    model.fit(X_train, y_train)
    
    cv_scores_dict = {
        'mean_f1': cv_scores.mean(),
        'std_f1': cv_scores.std(),
        'cv_scores': cv_scores
    }
    
    print(f"  CV F1 Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return model, cv_scores_dict


def train_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: Dict[str, Any] = None
) -> Tuple[SVC, Dict[str, float]]:
    """
    Train an SVM classifier.
    
    Args:
        X_train: Training features
        y_train: Training labels
        params: Model parameters (uses config defaults if None)
        
    Returns:
        Tuple of (trained_model, cv_scores_dict)
    """
    if params is None:
        params = SVM_PARAMS
    
    print("\nTraining SVM...")
    model = SVC(**params, probability=True)  # probability=True for ROC curve
    
    # Cross-validation
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1')
    
    # Train on full training set
    model.fit(X_train, y_train)
    
    cv_scores_dict = {
        'mean_f1': cv_scores.mean(),
        'std_f1': cv_scores.std(),
        'cv_scores': cv_scores
    }
    
    print(f"  CV F1 Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return model, cv_scores_dict


def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: Dict[str, Any] = None
) -> Tuple[LogisticRegression, Dict[str, float]]:
    """
    Train a Logistic Regression classifier.
    
    Args:
        X_train: Training features
        y_train: Training labels
        params: Model parameters (uses config defaults if None)
        
    Returns:
        Tuple of (trained_model, cv_scores_dict)
    """
    if params is None:
        params = LOGISTIC_REGRESSION_PARAMS
    
    print("\nTraining Logistic Regression...")
    model = LogisticRegression(**params)
    
    # Cross-validation
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1')
    
    # Train on full training set
    model.fit(X_train, y_train)
    
    cv_scores_dict = {
        'mean_f1': cv_scores.mean(),
        'std_f1': cv_scores.std(),
        'cv_scores': cv_scores
    }
    
    print(f"  CV F1 Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return model, cv_scores_dict


def train_all_models(
    X_train: np.ndarray,
    y_train: np.ndarray
) -> Dict[str, Tuple[Any, Dict[str, float]]]:
    """
    Train all models and return them with their CV scores.
    
    Args:
        X_train: Training features
        y_train: Training labels
        
    Returns:
        Dictionary mapping model name to (model, cv_scores_dict)
    """
    models = {}
    
    # Train Random Forest
    rf_model, rf_scores = train_random_forest(X_train, y_train)
    models['random_forest'] = (rf_model, rf_scores)
    
    # Train SVM
    svm_model, svm_scores = train_svm(X_train, y_train)
    models['svm'] = (svm_model, svm_scores)
    
    # Train Logistic Regression
    lr_model, lr_scores = train_logistic_regression(X_train, y_train)
    models['logistic_regression'] = (lr_model, lr_scores)
    
    # Print comparison
    print("\n" + "="*60)
    print("CROSS-VALIDATION RESULTS COMPARISON")
    print("="*60)
    for name, (model, scores) in models.items():
        print(f"{name:20s}: F1 = {scores['mean_f1']:.4f} (+/- {scores['std_f1'] * 2:.4f})")
    
    return models


def select_best_model(models: Dict[str, Tuple[Any, Dict[str, float]]]) -> Tuple[str, Any]:
    """
    Select the best model based on cross-validation F1 score.
    
    Args:
        models: Dictionary of trained models with CV scores
        
    Returns:
        Tuple of (best_model_name, best_model)
    """
    best_name = None
    best_score = -1
    best_model = None
    
    for name, (model, scores) in models.items():
        if scores['mean_f1'] > best_score:
            best_score = scores['mean_f1']
            best_name = name
            best_model = model
    
    print(f"\nBest model: {best_name} (CV F1: {best_score:.4f})")
    
    return best_name, best_model

