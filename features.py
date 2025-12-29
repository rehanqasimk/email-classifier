"""
Feature extraction module for email phishing classifier.
Implements TF-IDF vectorization and optional metadata features.
"""

import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import Optional, Tuple
from config import (
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
    TFIDF_MIN_DF,
    TFIDF_MAX_DF,
    TFIDF_STOP_WORDS
)


class FeatureExtractor:
    """
    Handles feature extraction for email text classification.
    """
    
    def __init__(
        self,
        max_features: int = TFIDF_MAX_FEATURES,
        ngram_range: Tuple[int, int] = TFIDF_NGRAM_RANGE,
        min_df: int = TFIDF_MIN_DF,
        max_df: float = TFIDF_MAX_DF,
        stop_words: Optional[str] = TFIDF_STOP_WORDS
    ):
        """
        Initialize the feature extractor.
        
        Args:
            max_features: Maximum number of features for TF-IDF
            ngram_range: Range of n-grams to extract
            min_df: Minimum document frequency
            max_df: Maximum document frequency
            stop_words: Language for stop words removal
        """
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            stop_words=stop_words,
            lowercase=True,
            strip_accents='unicode'
        )
        self.is_fitted = False
    
    def fit(self, texts: pd.Series) -> 'FeatureExtractor':
        """
        Fit the TF-IDF vectorizer on training texts.
        
        Args:
            texts: Series of text strings
            
        Returns:
            Self for method chaining
        """
        print(f"Fitting TF-IDF vectorizer on {len(texts)} texts...")
        self.vectorizer.fit(texts)
        self.is_fitted = True
        print(f"  Extracted {len(self.vectorizer.vocabulary_)} features")
        return self
    
    def transform(self, texts: pd.Series) -> np.ndarray:
        """
        Transform texts to TF-IDF features.
        
        Args:
            texts: Series of text strings
            
        Returns:
            TF-IDF feature matrix
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted before transform!")
        
        return self.vectorizer.transform(texts)
    
    def fit_transform(self, texts: pd.Series) -> np.ndarray:
        """
        Fit and transform texts in one step.
        
        Args:
            texts: Series of text strings
            
        Returns:
            TF-IDF feature matrix
        """
        return self.fit(texts).transform(texts)
    
    def get_feature_names(self) -> list:
        """
        Get feature names from the vectorizer.
        
        Returns:
            List of feature names
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted first!")
        
        return self.vectorizer.get_feature_names_out().tolist()


def extract_metadata_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract optional metadata features from email text.
    
    Args:
        df: DataFrame with 'text' column
        
    Returns:
        DataFrame with additional metadata feature columns
    """
    metadata_df = pd.DataFrame(index=df.index)
    
    # Text length
    metadata_df['text_length'] = df['text'].str.len()
    
    # Word count
    metadata_df['word_count'] = df['text'].str.split().str.len()
    
    # Average word length
    words = df['text'].str.split()
    metadata_df['avg_word_length'] = words.apply(
        lambda x: np.mean([len(w) for w in x]) if x else 0
    )
    
    # URL count (simple pattern matching)
    url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    metadata_df['url_count'] = df['text'].str.count(url_pattern)
    
    # Suspicious patterns
    suspicious_patterns = [
        r'\b(click|here|urgent|verify|account|suspended|limited time)\b',
        r'\b(free|winner|prize|congratulations|claim now)\b',
        r'\$\d+',  # Dollar amounts
        r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b',  # Credit card pattern
    ]
    
    for i, pattern in enumerate(suspicious_patterns):
        metadata_df[f'suspicious_pattern_{i+1}'] = df['text'].str.count(pattern, flags=re.IGNORECASE)
    
    # Exclamation and question marks
    metadata_df['exclamation_count'] = df['text'].str.count('!')
    metadata_df['question_count'] = df['text'].str.count('?')
    
    # Uppercase ratio
    metadata_df['uppercase_ratio'] = df['text'].apply(
        lambda x: sum(1 for c in x if c.isupper()) / len(x) if len(x) > 0 else 0
    )
    
    return metadata_df


def create_features(
    train_texts: pd.Series,
    test_texts: Optional[pd.Series] = None,
    use_metadata: bool = False,
    train_df: Optional[pd.DataFrame] = None,
    test_df: Optional[pd.DataFrame] = None
) -> Tuple[np.ndarray, Optional[np.ndarray], FeatureExtractor]:
    """
    Create features for training and optionally testing.
    
    Args:
        train_texts: Training text data
        test_texts: Optional test text data
        use_metadata: Whether to include metadata features
        train_df: Optional training DataFrame for metadata extraction
        test_df: Optional test DataFrame for metadata extraction
        
    Returns:
        Tuple of (train_features, test_features, feature_extractor)
    """
    # Initialize feature extractor
    feature_extractor = FeatureExtractor()
    
    # Extract TF-IDF features
    train_tfidf = feature_extractor.fit_transform(train_texts)
    
    if test_texts is not None:
        test_tfidf = feature_extractor.transform(test_texts)
    else:
        test_tfidf = None
    
    # Add metadata features if requested
    if use_metadata:
        if train_df is None:
            train_df = pd.DataFrame({'text': train_texts})
        if test_df is None and test_texts is not None:
            test_df = pd.DataFrame({'text': test_texts})
        
        train_metadata = extract_metadata_features(train_df)
        train_features = np.hstack([train_tfidf.toarray(), train_metadata.values])
        
        if test_tfidf is not None:
            test_metadata = extract_metadata_features(test_df)
            test_features = np.hstack([test_tfidf.toarray(), test_metadata.values])
        else:
            test_features = None
    else:
        train_features = train_tfidf.toarray()
        test_features = test_tfidf.toarray() if test_tfidf is not None else None
    
    print(f"Training features shape: {train_features.shape}")
    if test_features is not None:
        print(f"Test features shape: {test_features.shape}")
    
    return train_features, test_features, feature_extractor


if __name__ == "__main__":
    # Test feature extraction
    import re
    sample_texts = pd.Series([
        "Click here to verify your account http://example.com",
        "This is a legitimate email from your bank",
        "URGENT: Your account will be suspended!",
        "Meeting scheduled for tomorrow at 3pm"
    ])
    
    extractor = FeatureExtractor(max_features=100)
    features = extractor.fit_transform(sample_texts)
    print(f"Feature matrix shape: {features.shape}")
    print(f"Number of features: {len(extractor.get_feature_names())}")

