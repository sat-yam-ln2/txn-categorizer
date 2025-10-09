# Raw Transaction Data

This directory contains the raw transaction data files used for training and testing the transaction categorizer model.

## Files

- `transactions.csv`: Primary dataset with bank transaction data
- `bank.csv`: Raw bank transaction export
- `bank.xlsx`: Original Excel export from banking system

## Data Format

The `transactions.csv` file contains the following columns:

- `account_no`: Bank account number
- `date`: Transaction date (may be in multiple formats)
- `transaction_details`: Description of the transaction
- `chq_no`: Check number (if applicable)
- `val_date`: Value date of the transaction
- `withdrawal_amt`: Amount withdrawn (if applicable)
- `deposit_amt`: Amount deposited (if applicable)
- `amount`: Net transaction amount (positive for deposits, negative for withdrawals)
- `balance_amt`: Account balance after the transaction

## Data Sources

The data is sourced from [kaggle.com](https://www.kaggle.com/datasets/shivamb/bank-transaction-data) and represents a sample of anonymized bank transactions.

## Data Preprocessing

The raw data is preprocessed using the `preprocess_data.py` script in the `scripts` directory, which:

1. Cleans transaction descriptions
2. Normalizes dates and amounts
3. Creates derived features
4. Splits the data into train, validation, and test sets

The processed data is saved in the `data/processed` directory.