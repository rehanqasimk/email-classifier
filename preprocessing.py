"""
Data preprocessing module for email phishing classifier.
Handles text cleaning, label standardization, and data combination.
"""

import pandas as pd
import numpy as np
import re
from pathlib import Path
from typing import Optional
from config import DATASET_PATH


def clean_text(text: str) -> str:
    """
    Clean email text by removing special characters and normalizing.
    
    Args:
        text: Raw text string
        
    Returns:
        Cleaned text string
    """
    if pd.isna(text) or text == '':
        return ''
    
    # Convert to string if not already
    text = str(text)
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove leading/trailing whitespace
    text = text.strip()
    
    return text


def combine_text_fields(row: pd.Series) -> str:
    """
    Combine text fields from a row (subject + body or text_combined).
    
    Args:
        row: DataFrame row
        
    Returns:
        Combined text string
    """
    text_parts = []
    
    # Check for text_combined column
    if 'text_combined' in row.index and pd.notna(row['text_combined']):
        text_parts.append(str(row['text_combined']))
    
    # Check for subject + body columns
    if 'subject' in row.index and pd.notna(row['subject']):
        text_parts.append(str(row['subject']))
    
    if 'body' in row.index and pd.notna(row['body']):
        text_parts.append(str(row['body']))
    
    # Combine all text parts
    combined = ' '.join(text_parts)
    
    return combined if combined else ''


def standardize_label(label) -> int:
    """
    Standardize label to binary format (0 = legitimate, 1 = phishing).
    
    Args:
        label: Label value (can be int, str, or other)
        
    Returns:
        Standardized binary label (0 or 1)
    """
    if pd.isna(label):
        return None
    
    # Convert to string and lowercase for comparison
    label_str = str(label).lower().strip()
    
    # Map various label formats to binary
    if label_str in ['0', 'legitimate', 'ham', 'safe', 'normal', '0.0']:
        return 0
    elif label_str in ['1', 'phishing', 'spam', 'malicious', 'fraud', '1.0']:
        return 1
    else:
        # Try to convert to int
        try:
            label_int = int(float(label))
            return 1 if label_int == 1 else 0
        except (ValueError, TypeError):
            # Default to 0 if unclear
            return 0


def load_and_preprocess_dataset(dataset_path: str = DATASET_PATH) -> pd.DataFrame:
    """
    Load all CSV files, preprocess, and combine into a single dataset.
    
    Args:
        dataset_path: Path to the dataset directory
        
    Returns:
        Combined and preprocessed DataFrame with 'text' and 'label' columns
    """
    dataset_dir = Path(dataset_path)
    
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")
    
    csv_files = list(dataset_dir.glob("*.csv"))
    all_dataframes = []
    
    print(f"Loading and preprocessing {len(csv_files)} CSV files...")
    
    for csv_file in csv_files:
        print(f"  Processing {csv_file.name}...")
        try:
            df = pd.read_csv(csv_file)
            
            # Create unified text column
            if 'text_combined' in df.columns:
                df['text'] = df['text_combined'].apply(clean_text)
            elif 'subject' in df.columns or 'body' in df.columns:
                df['text'] = df.apply(combine_text_fields, axis=1)
                df['text'] = df['text'].apply(clean_text)
            else:
                # Try to find any text-like column
                text_cols = [col for col in df.columns if 
                           'text' in col.lower() or 'content' in col.lower()]
                if text_cols:
                    df['text'] = df[text_cols[0]].apply(clean_text)
                else:
                    print(f"    Warning: No text column found in {csv_file.name}, skipping...")
                    continue
            
            # Standardize label
            if 'label' in df.columns:
                df['label'] = df['label'].apply(standardize_label)
            else:
                print(f"    Warning: No label column found in {csv_file.name}, skipping...")
                continue
            
            # Select only text and label columns
            df = df[['text', 'label']].copy()
            
            # Remove rows with empty text or null labels
            df = df[df['text'].str.len() > 0]
            df = df[df['label'].notna()]
            
            print(f"    Added {len(df)} rows")
            all_dataframes.append(df)
            
        except Exception as e:
            print(f"    Error processing {csv_file.name}: {e}")
            continue
    
    if not all_dataframes:
        raise ValueError("No valid dataframes were loaded!")
    
    # Combine all dataframes
    combined_df = pd.concat(all_dataframes, ignore_index=True)
    
    # Remove duplicates
    initial_len = len(combined_df)
    combined_df = combined_df.drop_duplicates(subset=['text'])
    duplicates_removed = initial_len - len(combined_df)
    
    if duplicates_removed > 0:
        print(f"\nRemoved {duplicates_removed} duplicate rows")
    
    # Shuffle the dataset
    combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"\nFinal dataset: {len(combined_df)} rows")
    print(f"Label distribution:")
    label_counts = combined_df['label'].value_counts().sort_index()
    for label, count in label_counts.items():
        percentage = (count / len(combined_df)) * 100
        label_name = "Phishing" if label == 1 else "Legitimate"
        print(f"  {label_name} ({label}): {count} ({percentage:.2f}%)")
    
    return combined_df


def preprocess_text(text: str) -> str:
    """
    Preprocess a single text string for inference.
    Same cleaning as used in training.
    
    Args:
        text: Raw text string
        
    Returns:
        Preprocessed text string
    """
    return clean_text(text)


if __name__ == "__main__":
    df = load_and_preprocess_dataset()
    print(f"\nDataset shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())

