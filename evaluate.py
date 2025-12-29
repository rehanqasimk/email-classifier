"""
Model evaluation module for email phishing classifier.
Calculates comprehensive metrics and generates visualizations.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    classification_report
)
from typing import Any, Tuple
from pathlib import Path
from config import (
    EVALUATION_DIR,
    CONFUSION_MATRIX_FILENAME,
    ROC_CURVE_FILENAME,
    FEATURE_IMPORTANCE_FILENAME
)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Calculate comprehensive classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0)
    }
    
    return metrics


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    save_path: str = None
) -> None:
    """
    Plot and save confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        model_name: Name of the model
        save_path: Path to save the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Legitimate', 'Phishing'],
        yticklabels=['Legitimate', 'Phishing']
    )
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    plt.close()


def plot_roc_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    model_name: str = "Model",
    save_path: str = None
) -> float:
    """
    Plot and save ROC curve.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities for positive class
        model_name: Name of the model
        save_path: Path to save the plot
        
    Returns:
        ROC-AUC score
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    auc_score = roc_auc_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc_score:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name}')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curve saved to {save_path}")
    
    plt.close()
    
    return auc_score


def plot_feature_importance(
    model: Any,
    feature_names: list,
    top_n: int = 20,
    model_name: str = "Model",
    save_path: str = None
) -> None:
    """
    Plot feature importance for tree-based models.
    
    Args:
        model: Trained model with feature_importances_ attribute
        feature_names: List of feature names
        top_n: Number of top features to display
        model_name: Name of the model
        save_path: Path to save the plot
    """
    if not hasattr(model, 'feature_importances_'):
        print(f"Model {model_name} does not support feature importance visualization")
        return
    
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(top_n), importances[indices])
    plt.yticks(range(top_n), [feature_names[i] for i in indices])
    plt.xlabel('Importance')
    plt.title(f'Top {top_n} Feature Importances - {model_name}')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature importance plot saved to {save_path}")
    
    plt.close()


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str = "Model",
    feature_names: list = None,
    evaluation_dir: str = EVALUATION_DIR
) -> dict:
    """
    Comprehensive model evaluation with metrics and visualizations.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        model_name: Name of the model
        feature_names: List of feature names (for feature importance)
        evaluation_dir: Directory to save evaluation results
        
    Returns:
        Dictionary of evaluation results
    """
    print(f"\nEvaluating {model_name}...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]  # Probability of positive class
    
    # Calculate metrics
    metrics = calculate_metrics(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_pred_proba)
    metrics['roc_auc'] = auc_score
    
    # Print metrics
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1 Score:  {metrics['f1_score']:.4f}")
    print(f"  ROC-AUC:   {auc_score:.4f}")
    
    # Print classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Phishing']))
    
    # Create evaluation directory
    eval_path = Path(evaluation_dir)
    eval_path.mkdir(parents=True, exist_ok=True)
    
    # Generate visualizations
    cm_path = eval_path / f"{model_name.lower().replace(' ', '_')}_{CONFUSION_MATRIX_FILENAME}"
    roc_path = eval_path / f"{model_name.lower().replace(' ', '_')}_{ROC_CURVE_FILENAME}"
    
    plot_confusion_matrix(y_test, y_pred, model_name, str(cm_path))
    plot_roc_curve(y_test, y_pred_proba, model_name, str(roc_path))
    
    # Feature importance (if supported)
    if feature_names is not None:
        fi_path = eval_path / f"{model_name.lower().replace(' ', '_')}_{FEATURE_IMPORTANCE_FILENAME}"
        plot_feature_importance(model, feature_names, model_name=model_name, save_path=str(fi_path))
    
    # Store results
    results = {
        'model_name': model_name,
        'metrics': metrics,
        'y_true': y_test,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }
    
    return results


def compare_models(
    models: dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list = None,
    evaluation_dir: str = EVALUATION_DIR
) -> pd.DataFrame:
    """
    Evaluate and compare multiple models.
    
    Args:
        models: Dictionary of model_name -> (model, cv_scores)
        X_test: Test features
        y_test: Test labels
        feature_names: List of feature names
        evaluation_dir: Directory to save evaluation results
        
    Returns:
        DataFrame comparing all models
    """
    comparison_results = []
    
    for model_name, (model, cv_scores) in models.items():
        results = evaluate_model(
            model, X_test, y_test, model_name, feature_names, evaluation_dir
        )
        
        comparison_results.append({
            'Model': model_name,
            'CV_F1_Mean': cv_scores['mean_f1'],
            'CV_F1_Std': cv_scores['std_f1'],
            'Test_Accuracy': results['metrics']['accuracy'],
            'Test_Precision': results['metrics']['precision'],
            'Test_Recall': results['metrics']['recall'],
            'Test_F1': results['metrics']['f1_score'],
            'Test_ROC_AUC': results['metrics']['roc_auc']
        })
    
    comparison_df = pd.DataFrame(comparison_results)
    
    print("\n" + "="*80)
    print("MODEL COMPARISON SUMMARY")
    print("="*80)
    print(comparison_df.to_string(index=False))
    
    # Save comparison
    eval_path = Path(evaluation_dir)
    eval_path.mkdir(parents=True, exist_ok=True)
    comparison_path = eval_path / "model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)
    print(f"\nModel comparison saved to {comparison_path}")
    
    return comparison_df

