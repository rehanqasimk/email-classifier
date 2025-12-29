"""
Inference pipeline for email phishing classifier.
Loads saved models and makes predictions on new emails.
"""

import numpy as np
from typing import Union, Tuple
from preprocessing import preprocess_text
from model_utils import load_model
from config import MODEL_DIR


class EmailClassifier:
    """
    Email phishing classifier for inference.
    """
    
    def __init__(self, model_name: str = "best_model", model_dir: str = MODEL_DIR):
        """
        Initialize the classifier by loading saved model and vectorizer.
        
        Args:
            model_name: Name of the saved model
            model_dir: Directory where models are saved
        """
        print(f"Loading model: {model_name}")
        self.model, self.vectorizer = load_model(model_name, model_dir)
        self.model_name = model_name
        print("Classifier ready!")
    
    def predict(self, email_text: str) -> Tuple[int, float]:
        """
        Predict if an email is phishing.
        
        Args:
            email_text: Raw email text (subject + body)
            
        Returns:
            Tuple of (prediction, confidence)
            - prediction: 0 for legitimate, 1 for phishing
            - confidence: Probability score (0-1)
        """
        # Preprocess text
        cleaned_text = preprocess_text(email_text)
        
        if not cleaned_text or len(cleaned_text.strip()) == 0:
            raise ValueError("Email text is empty after preprocessing")
        
        # Vectorize
        text_vector = self.vectorizer.transform([cleaned_text])
        
        # Predict
        prediction = self.model.predict(text_vector)[0]
        probabilities = self.model.predict_proba(text_vector)[0]
        
        # Get confidence (probability of predicted class)
        confidence = probabilities[prediction]
        
        return int(prediction), float(confidence)
    
    def predict_proba(self, email_text: str) -> dict:
        """
        Get probability distribution over classes.
        
        Args:
            email_text: Raw email text (subject + body)
            
        Returns:
            Dictionary with probabilities for each class
        """
        # Preprocess text
        cleaned_text = preprocess_text(email_text)
        
        if not cleaned_text or len(cleaned_text.strip()) == 0:
            raise ValueError("Email text is empty after preprocessing")
        
        # Vectorize
        text_vector = self.vectorizer.transform([cleaned_text])
        
        # Get probabilities
        probabilities = self.model.predict_proba(text_vector)[0]
        
        return {
            'legitimate': float(probabilities[0]),
            'phishing': float(probabilities[1])
        }
    
    def predict_batch(self, email_texts: list) -> list:
        """
        Predict on multiple emails at once.
        
        Args:
            email_texts: List of email text strings
            
        Returns:
            List of tuples (prediction, confidence) for each email
        """
        # Preprocess all texts
        cleaned_texts = [preprocess_text(text) for text in email_texts]
        
        # Filter out empty texts
        valid_indices = [i for i, text in enumerate(cleaned_texts) if text and len(text.strip()) > 0]
        valid_texts = [cleaned_texts[i] for i in valid_indices]
        
        if not valid_texts:
            raise ValueError("All email texts are empty after preprocessing")
        
        # Vectorize
        text_vectors = self.vectorizer.transform(valid_texts)
        
        # Predict
        predictions = self.model.predict(text_vectors)
        probabilities = self.model.predict_proba(text_vectors)
        
        # Get confidences
        confidences = [probabilities[i][pred] for i, pred in enumerate(predictions)]
        
        # Create results for all inputs
        results = []
        valid_idx = 0
        for i in range(len(email_texts)):
            if i in valid_indices:
                results.append((int(predictions[valid_idx]), float(confidences[valid_idx])))
                valid_idx += 1
            else:
                results.append((None, 0.0))  # Invalid input
        
        return results


def predict_email(email_text: str, model_name: str = "best_model") -> dict:
    """
    Convenience function to predict a single email.
    
    Args:
        email_text: Raw email text
        model_name: Name of the saved model
        
    Returns:
        Dictionary with prediction results
    """
    classifier = EmailClassifier(model_name)
    prediction, confidence = classifier.predict(email_text)
    probabilities = classifier.predict_proba(email_text)
    
    return {
        'prediction': 'phishing' if prediction == 1 else 'legitimate',
        'confidence': confidence,
        'probabilities': probabilities
    }


if __name__ == "__main__":
    # Example usage
    sample_emails = [
        "Click here to verify your account: http://suspicious-site.com/verify",
        "Meeting scheduled for tomorrow at 3pm in conference room A",
        "URGENT: Your account will be suspended! Click now to prevent this!",
        "Thank you for your purchase. Your order has been confirmed."
    ]
    
    print("Loading classifier...")
    classifier = EmailClassifier()
    
    print("\nPredictions:")
    print("="*80)
    for i, email in enumerate(sample_emails, 1):
        try:
            prediction, confidence = classifier.predict(email)
            label = "PHISHING" if prediction == 1 else "LEGITIMATE"
            print(f"\nEmail {i}:")
            print(f"  Text: {email[:60]}...")
            print(f"  Prediction: {label}")
            print(f"  Confidence: {confidence:.4f}")
        except Exception as e:
            print(f"\nEmail {i}: Error - {e}")

