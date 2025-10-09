"""
Comprehensive preprocessing functions for transaction categorization.

This module provides centralized preprocessing functions for reproducibility
between embedding, clustering, training, and inference pipelines.
"""

import re
import numpy as np
import pandas as pd
from typing import Union, Dict, Any
import math


# Common banking abbreviations and their expansions
ABBREVIATION_MAP = {
    # Transfer related
    'trf': 'transfer',
    'transfe': 'transfer',
    'txn': 'transaction',
    'frm': 'from',
    'from': 'from',
    
    # Deposit related
    'dep': 'deposit',
    'cashdep': 'cash deposit',
    
    # Banking systems
    'neft': 'national electronic fund transfer',
    'rtgs': 'real time gross settlement',
    'imps': 'immediate payment service',
    'fdrl': 'federal',
    'aeps': 'aadhaar enabled payment system',
    'nfs': 'national financial switch',
    
    # Check related
    'chq': 'cheque',
    'ckr': 'cheque',
    
    # Settlement
    'sett': 'settlement',
    'settl': 'settlement',
    
    # Common bank abbreviations
    'sbin': 'state bank of india',
    'hdfc': 'housing development finance corporation',
    'icici': 'industrial credit investment corporation of india',
    'axis': 'axis bank',
    'pnb': 'punjab national bank',
    'boi': 'bank of india',
    'upi': 'unified payments interface',
    
    # Payment related
    'pmt': 'payment',
    'pymnt': 'payment',
    'bill': 'bill payment',
    
    # Other common abbreviations
    'ac': 'account',
    'acc': 'account',
    'amt': 'amount',
    'bal': 'balance',
    'dr': 'debit',
    'cr': 'credit',
    'ow': 'outward',
    'iw': 'inward',
    'rtn': 'return',
    'ref': 'reference',
    'tp': 'transaction point',
    'wd': 'withdrawal',
    'wdl': 'withdrawal',
}


def clean_text(text: Union[str, None], 
               expand_abbreviations: bool = True,
               remove_account_numbers: bool = True,
               remove_reference_numbers: bool = False,
               max_length: int = None) -> str:
    """
    Clean and normalize transaction text.
    
    This function performs comprehensive text cleaning including:
    - Lowercasing
    - Expanding common banking abbreviations
    - Removing repeated spaces and punctuation
    - Optionally removing account and reference numbers
    
    Args:
        text: Input transaction description text
        expand_abbreviations: Whether to expand common banking abbreviations
        remove_account_numbers: Whether to remove account number patterns
        remove_reference_numbers: Whether to remove reference number patterns
        max_length: Maximum length of output text (truncate if longer)
        
    Returns:
        Cleaned and normalized text string
        
    Examples:
        >>> clean_text("TRF FRM INDIAFORENSIC SERVICES")
        'transfer from indiaforensic services'
        
        >>> clean_text("NEFT/SBIN616107104703/Indfor")
        'national electronic fund transfer indfor'
        
        >>> clean_text("CASHDEP/NOIDA/TP")
        'cash deposit noida transaction point'
    """
    # Handle None or empty input
    if not text or not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower().strip()
    
    # Remove extra whitespace and newlines
    text = re.sub(r'\s+', ' ', text)
    
    # Remove common separators and replace with spaces
    text = re.sub(r'[/\-_|\\]+', ' ', text)
    
    # Remove most punctuation but keep spaces and alphanumeric
    text = re.sub(r'[^\w\s]', ' ', text)
    
    # Remove account number patterns (long sequences of digits)
    if remove_account_numbers:
        # Remove sequences of 8+ digits (likely account numbers)
        text = re.sub(r'\b\d{8,}\b', '', text)
    
    # Remove reference number patterns
    if remove_reference_numbers:
        # Remove patterns like alphanumeric codes (6+ chars with both letters and numbers)
        text = re.sub(r'\b(?=.*[a-z])(?=.*\d)[a-z0-9]{6,}\b', '', text)
    
    # Split into tokens for processing
    tokens = text.split()
    
    # Expand abbreviations
    if expand_abbreviations:
        expanded_tokens = []
        for token in tokens:
            # Check for exact match first
            if token in ABBREVIATION_MAP:
                expanded_tokens.extend(ABBREVIATION_MAP[token].split())
            else:
                # Check for partial matches at word boundaries
                expanded_token = token
                for abbrev, expansion in ABBREVIATION_MAP.items():
                    # Replace abbreviation if it's a complete word part
                    pattern = r'\b' + re.escape(abbrev) + r'\b'
                    expanded_token = re.sub(pattern, expansion, expanded_token)
                expanded_tokens.extend(expanded_token.split())
        tokens = expanded_tokens
    
    # Remove very short tokens (1-2 characters) that are likely noise
    # But keep important short tokens like 'to', 'in', 'ac', etc.
    important_short = {'to', 'in', 'on', 'at', 'by', 'or', 'of', 'ac', 'no', 'id'}
    tokens = [token for token in tokens if len(token) > 2 or token in important_short]
    
    # Remove empty tokens
    tokens = [token for token in tokens if token.strip()]
    
    # Join back and clean up spacing
    cleaned_text = ' '.join(tokens)
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()
    
    # Truncate if max_length specified
    if max_length and len(cleaned_text) > max_length:
        cleaned_text = cleaned_text[:max_length].strip()
    
    return cleaned_text


def normalize_amount(amount: Union[float, int, str, None]) -> Dict[str, float]:
    """
    Normalize transaction amount and create derived features.
    
    Converts amount to float and creates additional features:
    - abs_amount: Absolute value of amount
    - log_amount: log1p of absolute amount for handling large ranges
    
    Args:
        amount: Transaction amount (can be string, float, int, or None)
        
    Returns:
        Dictionary containing:
        - amount: Original amount as float
        - abs_amount: Absolute amount
        - log_amount: log1p(abs_amount) for log-normal scaling
        
    Examples:
        >>> normalize_amount(1000.50)
        {'amount': 1000.5, 'abs_amount': 1000.5, 'log_amount': 6.908}
        
        >>> normalize_amount(-5000)
        {'amount': -5000.0, 'abs_amount': 5000.0, 'log_amount': 8.517}
        
        >>> normalize_amount("₹1,234.56")
        {'amount': 1234.56, 'abs_amount': 1234.56, 'log_amount': 7.118}
    """
    # Handle missing values
    if amount is None or (isinstance(amount, str) and not amount.strip()):
        return {
            'amount': 0.0,
            'abs_amount': 0.0,
            'log_amount': 0.0
        }
    
    # Convert to string for processing if needed
    if isinstance(amount, (int, float)):
        if np.isnan(amount) or np.isinf(amount):
            return {
                'amount': 0.0,
                'abs_amount': 0.0,
                'log_amount': 0.0
            }
        normalized_amount = float(amount)
    else:
        # Handle string amounts
        amount_str = str(amount).strip()
        
        # Remove currency symbols and common formatting
        amount_str = re.sub(r'[₹$€£,\s]', '', amount_str)
        
        # Handle parentheses (negative numbers in accounting format)
        if amount_str.startswith('(') and amount_str.endswith(')'):
            amount_str = '-' + amount_str[1:-1]
        
        # Remove any remaining non-numeric characters except decimal point and minus
        amount_str = re.sub(r'[^\d.-]', '', amount_str)
        
        # Handle edge cases
        if not amount_str or amount_str == '-' or amount_str == '.':
            return {
                'amount': 0.0,
                'abs_amount': 0.0,
                'log_amount': 0.0
            }
        
        try:
            normalized_amount = float(amount_str)
        except ValueError:
            return {
                'amount': 0.0,
                'abs_amount': 0.0,
                'log_amount': 0.0
            }
    
    # Calculate derived features
    abs_amount = abs(normalized_amount)
    
    # Use log1p to handle zero amounts gracefully
    log_amount = math.log1p(abs_amount)
    
    return {
        'amount': normalized_amount,
        'abs_amount': abs_amount,
        'log_amount': log_amount
    }


def compute_direction(row: Union[pd.Series, dict]) -> Dict[str, Any]:
    """
    Compute transaction direction and related features.
    
    Determines if transaction is debit/credit based on withdrawal_amt and deposit_amt fields.
    Also provides additional direction-related features.
    
    Args:
        row: DataFrame row or dictionary containing transaction data
        
    Returns:
        Dictionary containing:
        - is_debit: True if withdrawal (withdrawal_amt not null), False if deposit
        - is_credit: True if deposit (deposit_amt not null), False if withdrawal
        - direction: String description ('debit', 'credit', or 'unknown')
        - direction_confidence: Confidence in direction determination (0.0 to 1.0)
        
    Examples:
        >>> row = {'withdrawal_amt': 1000.0, 'deposit_amt': None}
        >>> compute_direction(row)
        {'is_debit': True, 'is_credit': False, 'direction': 'debit', 'direction_confidence': 1.0}
        
        >>> row = {'withdrawal_amt': None, 'deposit_amt': 500.0}
        >>> compute_direction(row)
        {'is_debit': False, 'is_credit': True, 'direction': 'credit', 'direction_confidence': 1.0}
    """
    # Extract withdrawal and deposit amounts
    if isinstance(row, dict):
        withdrawal_amt = row.get('withdrawal_amt')
        deposit_amt = row.get('deposit_amt')
        amount = row.get('amount', 0)
        txn_type = row.get('txn_type', '')
    else:
        # Assume pandas Series
        withdrawal_amt = getattr(row, 'withdrawal_amt', None)
        deposit_amt = getattr(row, 'deposit_amt', None)
        amount = getattr(row, 'amount', 0)
        txn_type = getattr(row, 'txn_type', '')
    
    # Check if amounts are not null and not zero
    has_withdrawal = withdrawal_amt is not None and not (isinstance(withdrawal_amt, float) and np.isnan(withdrawal_amt)) and withdrawal_amt != 0
    has_deposit = deposit_amt is not None and not (isinstance(deposit_amt, float) and np.isnan(deposit_amt)) and deposit_amt != 0
    
    # Determine direction based on withdrawal/deposit amounts
    if has_withdrawal and not has_deposit:
        is_debit = True
        is_credit = False
        direction = 'debit'
        confidence = 1.0
    elif has_deposit and not has_withdrawal:
        is_debit = False
        is_credit = True
        direction = 'credit'
        confidence = 1.0
    elif has_withdrawal and has_deposit:
        # Both are present - use transaction type or amount sign as tiebreaker
        if isinstance(txn_type, str):
            if 'withdrawal' in txn_type.lower():
                is_debit = True
                is_credit = False
                direction = 'debit'
                confidence = 0.8
            elif 'deposit' in txn_type.lower():
                is_debit = False
                is_credit = True
                direction = 'credit'
                confidence = 0.8
            else:
                # Fall back to amount sign
                is_debit = amount < 0
                is_credit = amount >= 0
                direction = 'debit' if amount < 0 else 'credit'
                confidence = 0.6
        else:
            # Fall back to amount sign
            is_debit = amount < 0
            is_credit = amount >= 0
            direction = 'debit' if amount < 0 else 'credit'
            confidence = 0.6
    else:
        # Neither withdrawal nor deposit amount is available
        # Use amount sign or transaction type
        if isinstance(txn_type, str):
            if 'withdrawal' in txn_type.lower():
                is_debit = True
                is_credit = False
                direction = 'debit'
                confidence = 0.7
            elif 'deposit' in txn_type.lower():
                is_debit = False
                is_credit = True
                direction = 'credit'
                confidence = 0.7
            else:
                # Fall back to amount sign
                is_debit = amount < 0
                is_credit = amount >= 0
                direction = 'debit' if amount < 0 else 'credit'
                confidence = 0.5
        else:
            # Final fallback to amount sign
            is_debit = amount < 0
            is_credit = amount >= 0
            direction = 'debit' if amount < 0 else 'credit'
            confidence = 0.5
    
    return {
        'is_debit': is_debit,
        'is_credit': is_credit,
        'direction': direction,
        'direction_confidence': confidence
    }


def prepare_row(row: Union[pd.Series, dict], 
                clean_text_options: Dict[str, Any] = None,
                include_original: bool = True) -> Dict[str, Any]:
    """
    Prepare a complete transaction row with all preprocessing applied.
    
    This function applies all preprocessing steps and returns a dictionary
    with cleaned text, normalized amounts, and derived features.
    
    Args:
        row: DataFrame row or dictionary containing transaction data
        clean_text_options: Options to pass to clean_text function
        include_original: Whether to include original values in output
        
    Returns:
        Dictionary containing all processed features and derived values
        
    Example:
        >>> row = {
        ...     'transaction_details': 'TRF FRM BANK/AC12345/REF',
        ...     'amount': -1500.75,
        ...     'withdrawal_amt': 1500.75,
        ...     'deposit_amt': None
        ... }
        >>> prepare_row(row)
        {
            'transaction_details_cleaned': 'transfer from bank',
            'amount': -1500.75,
            'abs_amount': 1500.75,
            'log_amount': 7.313,
            'is_debit': True,
            'is_credit': False,
            'direction': 'debit',
            'direction_confidence': 1.0,
            ...
        }
    """
    if clean_text_options is None:
        clean_text_options = {
            'expand_abbreviations': True,
            'remove_account_numbers': True,
            'remove_reference_numbers': False
        }
    
    # Extract transaction details
    if isinstance(row, dict):
        transaction_details = row.get('transaction_details', '')
        amount = row.get('amount', 0)
    else:
        # Assume pandas Series
        transaction_details = getattr(row, 'transaction_details', '')
        amount = getattr(row, 'amount', 0)
    
    # Initialize result dictionary
    result = {}
    
    # Include original values if requested
    if include_original:
        if isinstance(row, dict):
            result.update(row)
        else:
            result.update(row.to_dict())
    
    # Clean transaction details
    result['transaction_details_cleaned'] = clean_text(transaction_details, **clean_text_options)
    
    # Also clean the clean_text field if it exists
    if isinstance(row, dict):
        clean_text_field = row.get('clean_text', '')
    else:
        clean_text_field = getattr(row, 'clean_text', '')
    
    if clean_text_field:
        result['clean_text_processed'] = clean_text(clean_text_field, **clean_text_options)
    
    # Normalize amount
    amount_features = normalize_amount(amount)
    result.update(amount_features)
    
    # Compute direction
    direction_features = compute_direction(row)
    result.update(direction_features)
    
    # Add text features
    cleaned_text = result['transaction_details_cleaned']
    result['text_length'] = len(cleaned_text)
    result['word_count'] = len(cleaned_text.split()) if cleaned_text else 0
    
    # Add common pattern indicators
    result['has_transfer'] = 'transfer' in cleaned_text
    result['has_payment'] = any(word in cleaned_text for word in ['payment', 'bill', 'pmt'])
    result['has_cash'] = 'cash' in cleaned_text
    result['has_electronic'] = any(word in cleaned_text for word in ['national electronic fund transfer', 'real time gross settlement', 'immediate payment service', 'upi', 'electronic'])
    result['has_internal'] = 'internal' in cleaned_text
    result['has_external'] = any(word in cleaned_text for word in ['external', 'outward', 'inward'])
    
    return result


def batch_preprocess(df: pd.DataFrame,
                     text_column: str = 'transaction_details',
                     clean_text_options: Dict[str, Any] = None,
                     include_original: bool = True) -> pd.DataFrame:
    """
    Apply preprocessing to an entire DataFrame.
    
    Args:
        df: Input DataFrame with transaction data
        text_column: Name of column containing transaction text
        clean_text_options: Options for text cleaning
        include_original: Whether to keep original columns
        
    Returns:
        DataFrame with all preprocessing applied
    """
    if clean_text_options is None:
        clean_text_options = {
            'expand_abbreviations': True,
            'remove_account_numbers': True,
            'remove_reference_numbers': False
        }
    
    # Apply preprocessing to each row
    processed_rows = []
    for _, row in df.iterrows():
        processed_row = prepare_row(row, clean_text_options, include_original)
        processed_rows.append(processed_row)
    
    return pd.DataFrame(processed_rows)


# Helper functions for specific use cases
def preprocess_for_embedding(text: str) -> str:
    """Preprocess text specifically for embedding models."""
    return clean_text(
        text,
        expand_abbreviations=True,
        remove_account_numbers=True,
        remove_reference_numbers=True,
        max_length=512
    )


def preprocess_for_clustering(text: str) -> str:
    """Preprocess text specifically for clustering analysis."""
    return clean_text(
        text,
        expand_abbreviations=True,
        remove_account_numbers=False,  # Keep account numbers for clustering
        remove_reference_numbers=True,
        max_length=None
    )


def preprocess_for_classification(text: str) -> str:
    """Preprocess text specifically for classification models."""
    return clean_text(
        text,
        expand_abbreviations=True,
        remove_account_numbers=True,
        remove_reference_numbers=False,  # Keep some reference info
        max_length=256
    )


if __name__ == "__main__":
    # Example usage and testing
    sample_texts = [
        "TRF FRM INDIAFORENSIC SERVICES",
        "NEFT/SBIN616107104703/Indfor", 
        "CASHDEP/NOIDA/TP",
        "FDRL/INTERNAL FUND TRANSFE",
        "IMPS OW 26032017 3C"
    ]
    
    print("Text Cleaning Examples:")
    print("=" * 50)
    for text in sample_texts:
        cleaned = clean_text(text)
        print(f"Original: {text}")
        print(f"Cleaned:  {cleaned}")
        print()
    
    print("Amount Normalization Examples:")
    print("=" * 50)
    sample_amounts = [1000.50, -5000, "₹1,234.56", "(500.00)", None]
    for amount in sample_amounts:
        normalized = normalize_amount(amount)
        print(f"Original: {amount}")
        print(f"Normalized: {normalized}")
        print()