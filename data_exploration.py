"""
Data exploration module for phishing email dataset.
Loads and analyzes all CSV files to understand data structure and quality.
"""

import pandas as pd
import os
from pathlib import Path
from config import DATASET_PATH


def load_all_datasets(dataset_path: str = DATASET_PATH) -> dict:
    """
    Load all CSV files from the dataset directory.
    
    Args:
        dataset_path: Path to the dataset directory
        
    Returns:
        Dictionary mapping filename to DataFrame
    """
    datasets = {}
    dataset_dir = Path(dataset_path)
    
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")
    
    csv_files = list(dataset_dir.glob("*.csv"))
    
    for csv_file in csv_files:
        print(f"Loading {csv_file.name}...")
        try:
            df = pd.read_csv(csv_file)
            datasets[csv_file.name] = df
            print(f"  Loaded {len(df)} rows, {len(df.columns)} columns")
        except Exception as e:
            print(f"  Error loading {csv_file.name}: {e}")
    
    return datasets


def analyze_dataset_structure(datasets: dict) -> pd.DataFrame:
    """
    Analyze the structure of all datasets.
    
    Args:
        datasets: Dictionary of filename -> DataFrame
        
    Returns:
        DataFrame with analysis results
    """
    analysis = []
    
    for filename, df in datasets.items():
        info = {
            'filename': filename,
            'rows': len(df),
            'columns': len(df.columns),
            'column_names': ', '.join(df.columns.tolist()),
            'missing_values': df.isnull().sum().sum(),
            'duplicate_rows': df.duplicated().sum()
        }
        
        # Check for label column
        if 'label' in df.columns:
            info['has_label'] = True
            info['label_distribution'] = df['label'].value_counts().to_dict()
            info['label_unique'] = df['label'].nunique()
        else:
            info['has_label'] = False
            info['label_distribution'] = {}
            info['label_unique'] = 0
        
        # Check for text columns
        text_columns = [col for col in df.columns if 'text' in col.lower() or 
                       'body' in col.lower() or 'subject' in col.lower() or
                       'content' in col.lower()]
        info['text_columns'] = ', '.join(text_columns) if text_columns else 'None'
        
        analysis.append(info)
    
    return pd.DataFrame(analysis)


def print_summary_statistics(datasets: dict):
    """
    Print summary statistics for all datasets.
    
    Args:
        datasets: Dictionary of filename -> DataFrame
    """
    print("\n" + "="*80)
    print("DATASET SUMMARY STATISTICS")
    print("="*80)
    
    for filename, df in datasets.items():
        print(f"\n{filename}:")
        print(f"  Shape: {df.shape}")
        print(f"  Columns: {', '.join(df.columns.tolist())}")
        print(f"  Missing values: {df.isnull().sum().sum()}")
        print(f"  Duplicate rows: {df.duplicated().sum()}")
        
        if 'label' in df.columns:
            print(f"  Label distribution:")
            label_counts = df['label'].value_counts().sort_index()
            for label, count in label_counts.items():
                percentage = (count / len(df)) * 100
                print(f"    Label {label}: {count} ({percentage:.2f}%)")
        
        # Check text column statistics
        text_cols = [col for col in df.columns if 'text' in col.lower() or 
                    'body' in col.lower() or 'subject' in col.lower()]
        if text_cols:
            for col in text_cols:
                if col in df.columns:
                    non_null = df[col].notna().sum()
                    avg_length = df[col].dropna().str.len().mean()
                    print(f"  {col}: {non_null} non-null, avg length: {avg_length:.1f} chars")


def explore_dataset(dataset_path: str = DATASET_PATH):
    """
    Main function to explore the dataset.
    
    Args:
        dataset_path: Path to the dataset directory
    """
    print("Loading datasets...")
    datasets = load_all_datasets(dataset_path)
    
    if not datasets:
        print("No datasets found!")
        return None
    
    print(f"\nLoaded {len(datasets)} dataset(s)")
    
    # Analyze structure
    structure_df = analyze_dataset_structure(datasets)
    print("\n" + "="*80)
    print("DATASET STRUCTURE ANALYSIS")
    print("="*80)
    print(structure_df.to_string(index=False))
    
    # Print summary statistics
    print_summary_statistics(datasets)
    
    return datasets, structure_df


if __name__ == "__main__":
    explore_dataset()

