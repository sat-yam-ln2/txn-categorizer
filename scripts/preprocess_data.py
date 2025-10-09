#!/usr/bin/env python3
"""
preprocess_data.py

Preprocesses raw transaction data by:
1. Cleaning transaction descriptions
2. Normalizing dates and numeric columns
3. Creating derived features
4. Splitting into train/val/test sets
5. Saving category mappings

Usage:
    python preprocess_data.py [--input INPUT] [--output_dir OUTPUT_DIR] [--random_state RANDOM_STATE]
"""

import argparse
import os
import json
import re
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from sklearn.model_selection import train_test_split
from tqdm import tqdm


# Add import from project modules
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.data.preprocessing import clean_transaction_description, normalize_amount

# Default paths
DEFAULT_INPUT = "data/raw/transactions.csv"
DEFAULT_OUTPUT_DIR = "data/processed"
DEFAULT_RANDOM_STATE = 42

# Define transaction categories based on patterns
# This is a simplified mapping - in production, you might want to use a more sophisticated approach
CATEGORY_PATTERNS = {
    "salary": [r"(?i)salary|trf from|payroll"],
    "internal_transfer": [r"(?i)internal fund|fdrl"],
    "payment": [r"(?i)payment|bill|pmt"],
    "withdrawal": [r"(?i)withdraw|atm"],
    "fee": [r"(?i)fee|charge|interest"],
    "deposit": [r"(?i)deposit"],
    "other": [r".*"]  # Fallback category
}

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Preprocess transaction data.")
    parser.add_argument(
        "--input", 
        type=str, 
        default=DEFAULT_INPUT,
        help=f"Path to input CSV file. Default: {DEFAULT_INPUT}"
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save processed files. Default: {DEFAULT_OUTPUT_DIR}"
    )
    parser.add_argument(
        "--random_state", 
        type=int, 
        default=DEFAULT_RANDOM_STATE,
        help=f"Random state for reproducibility. Default: {DEFAULT_RANDOM_STATE}"
    )
    return parser.parse_args()

def load_data(input_path):
    """
    Load transaction data from CSV.
    
    Args:
        input_path: Path to input CSV file.
        
    Returns:
        Loaded DataFrame.
    """
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    print(f"Loaded {len(df)} transactions.")
    return df

def preprocess_data(df):
    """
    Clean and preprocess transaction data.
    
    Args:
        df: Raw transaction DataFrame.
        
    Returns:
        Preprocessed DataFrame.
    """
    print("Preprocessing data...")
    # Make a copy to avoid modifying the original
    processed_df = df.copy()
    
    # Fix column issues - remove duplicate date column if present
    if list(processed_df.columns).count('date') > 1:
        # Keep the ISO format date column if it exists
        date_cols = [col for col in processed_df.columns if col == 'date']
        # Check if any column has ISO format dates
        for col in date_cols:
            sample = processed_df[col].iloc[0] if len(processed_df) > 0 else ''
            if re.match(r'^\d{4}-\d{2}-\d{2}$', str(sample)):
                # Keep this column and drop others
                keep_col = col
                break
        else:
            # If no ISO format found, keep the first date column
            keep_col = date_cols[0]
        
        # Create a list of columns to keep
        keep_columns = []
        for col in processed_df.columns:
            if col == 'date' and col != keep_col:
                continue  # Skip duplicate date columns
            keep_columns.append(col)
        processed_df = processed_df[keep_columns]
    
    # Ensure we have a proper date column
    if 'date' in processed_df.columns:
        # Try to convert to datetime, handling various formats
        processed_df['date'] = pd.to_datetime(processed_df['date'], errors='coerce')
        # If that fails, try val_date
        if processed_df['date'].isna().any() and 'val_date' in processed_df.columns:
            date_mask = processed_df['date'].isna()
            processed_df.loc[date_mask, 'date'] = pd.to_datetime(
                processed_df.loc[date_mask, 'val_date'], 
                errors='coerce',
                format='%d-%b-%y'  # Format like "29-Jun-17"
            )
    
    # Clean transaction details
    print("Cleaning transaction descriptions...")
    processed_df['clean_text'] = processed_df['transaction_details'].apply(
        lambda x: clean_transaction_description(str(x))
    )
    
    # Normalize amounts
    if 'amount' in processed_df.columns:
        # Amount column already exists
        processed_df['amount'] = processed_df['amount'].apply(normalize_amount)
    elif 'withdrawal_amt' in processed_df.columns and 'deposit_amt' in processed_df.columns:
        # Create amount column (negative for withdrawals, positive for deposits)
        processed_df['withdrawal_amt'] = processed_df['withdrawal_amt'].fillna(0).astype(float)
        processed_df['deposit_amt'] = processed_df['deposit_amt'].fillna(0).astype(float)
        processed_df['amount'] = processed_df['deposit_amt'] - processed_df['withdrawal_amt']
    
    # Create transaction type
    processed_df['txn_type'] = processed_df['amount'].apply(
        lambda x: 'Deposit' if x >= 0 else 'Withdrawal'
    )
    
    # Add category based on patterns
    print("Assigning categories based on transaction descriptions...")
    def assign_category(text):
        """Assign a category based on transaction description."""
        text = str(text).lower()
        for category, patterns in CATEGORY_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, text):
                    return category
        return "other"
    
    processed_df['category'] = processed_df['clean_text'].apply(assign_category)
    
    # Fill NaN values
    processed_df = processed_df.fillna({
        'chq_no': '',
        'clean_text': '',
        'transaction_details': ''
    })
    
    print("Preprocessing complete.")
    return processed_df

def split_data(df, output_dir, random_state=42):
    """
    Split data into train/validation/test sets and save to disk.
    
    Args:
        df: Preprocessed DataFrame.
        output_dir: Directory to save split datasets.
        random_state: Random seed for reproducibility.
    
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    print("Splitting data into train/validation/test sets...")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Split into train (70%), validation (15%), and test (15%)
    train_df, temp_df = train_test_split(
        df, 
        test_size=0.3, 
        random_state=random_state, 
        stratify=df['category']
    )
    
    val_df, test_df = train_test_split(
        temp_df, 
        test_size=0.5, 
        random_state=random_state, 
        stratify=temp_df['category']
    )
    
    # Save to disk
    train_path = os.path.join(output_dir, 'train.csv')
    val_path = os.path.join(output_dir, 'val.csv')
    test_path = os.path.join(output_dir, 'test.csv')
    
    print(f"Saving train set ({len(train_df)} records) to {train_path}")
    train_df.to_csv(train_path, index=False)
    
    print(f"Saving validation set ({len(val_df)} records) to {val_path}")
    val_df.to_csv(val_path, index=False)
    
    print(f"Saving test set ({len(test_df)} records) to {test_path}")
    test_df.to_csv(test_path, index=False)
    
    return train_df, val_df, test_df

def save_category_mapping(df, output_dir):
    """
    Save category mapping to JSON file.
    
    Args:
        df: Processed DataFrame with categories.
        output_dir: Directory to save mapping file.
    """
    print("Saving category mapping...")
    
    # Get unique categories
    categories = sorted(df['category'].unique())
    
    # Create mapping
    category_mapping = {
        'index_to_label': {i: cat for i, cat in enumerate(categories)},
        'label_to_index': {cat: i for i, cat in enumerate(categories)},
        'category_counts': df['category'].value_counts().to_dict()
    }
    
    # Save to disk
    mapping_path = os.path.join(output_dir, 'category_mapping.json')
    with open(mapping_path, 'w') as f:
        json.dump(category_mapping, f, indent=2)
    
    print(f"Category mapping saved to {mapping_path}")
    print(f"Found {len(categories)} unique categories.")
    return category_mapping

def main():
    """Main preprocessing pipeline."""
    args = parse_args()
    
    # Get the project root directory (parent of the scripts directory)
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # Make paths relative to project root
    input_path = args.input
    if not os.path.isabs(input_path):
        input_path = os.path.join(project_root, input_path)
    
    output_dir = args.output_dir
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(project_root, output_dir)
    
    # Load data
    df = load_data(input_path)
    
    # Preprocess data
    processed_df = preprocess_data(df)
    
    # Split and save data
    train_df, val_df, test_df = split_data(processed_df, output_dir, args.random_state)
    
    # Save category mapping
    category_mapping = save_category_mapping(processed_df, output_dir)
    
    print("Data preprocessing complete!")
    print(f"Train set: {len(train_df)} records")
    print(f"Validation set: {len(val_df)} records")
    print(f"Test set: {len(test_df)} records")
    print(f"Categories: {list(category_mapping['index_to_label'].values())}")

if __name__ == "__main__":
    main()