"""
Main orchestration script for email phishing classifier.
Coordinates the full pipeline: data loading, preprocessing, training, evaluation, and model saving.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from config import (
    DATASET_PATH,
    TEST_SIZE,
    RANDOM_STATE,
    SHUFFLE
)

from preprocessing import load_and_preprocess_dataset
from features import create_features, FeatureExtractor
from train import train_all_models, select_best_model
from evaluate import compare_models
from model_utils import save_model


def main():
    """
    Main pipeline for training the email phishing classifier.
    """
    print("="*80)
    print("EMAIL PHISHING CLASSIFIER - TRAINING PIPELINE")
    print("="*80)
    
    # Step 1: Load and preprocess data
    print("\n[Step 1/6] Loading and preprocessing dataset...")
    df = load_and_preprocess_dataset(DATASET_PATH)
    
    # Step 2: Split data
    print("\n[Step 2/6] Splitting data into train/test sets...")
    X = df['text']
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=SHUFFLE,
        stratify=y  # Maintain class distribution
    )
    
    print(f"  Training set: {len(X_train)} samples")
    print(f"  Test set: {len(X_test)} samples")
    print(f"  Training label distribution:")
    train_label_counts = y_train.value_counts().sort_index()
    for label, count in train_label_counts.items():
        label_name = "Phishing" if label == 1 else "Legitimate"
        print(f"    {label_name}: {count}")
    
    # Step 3: Feature extraction
    print("\n[Step 3/6] Extracting features...")
    X_train_features, X_test_features, feature_extractor = create_features(
        train_texts=X_train,
        test_texts=X_test
    )
    
    # Get feature names for evaluation
    feature_names = feature_extractor.get_feature_names()
    
    # Step 4: Train models
    print("\n[Step 4/6] Training models...")
    models = train_all_models(X_train_features, y_train.values)
    
    # Step 5: Evaluate models
    print("\n[Step 5/6] Evaluating models on test set...")
    comparison_df = compare_models(
        models=models,
        X_test=X_test_features,
        y_test=y_test.values,
        feature_names=feature_names
    )
    
    # Step 6: Save best model
    print("\n[Step 6/6] Saving best model...")
    best_model_name, best_model = select_best_model(models)
    
    save_model(
        model=best_model,
        vectorizer=feature_extractor.vectorizer,
        model_name="best_model"
    )
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print("="*80)
    print(f"\nBest model: {best_model_name}")
    print(f"Model and vectorizer saved to 'models/' directory")
    print(f"Evaluation results saved to 'evaluations/' directory")
    print("\nTo use the model for predictions, run:")
    print("  from predict import EmailClassifier")
    print("  classifier = EmailClassifier()")
    print("  prediction, confidence = classifier.predict('your email text here')")


if __name__ == "__main__":
    main()
