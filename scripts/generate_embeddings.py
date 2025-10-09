#!/usr/bin/env python3
"""
Generate embeddings for transaction categorization datasets.

This script processes train/val/test CSV files to generate sentence embeddings
using Sentence-BERT models. The embeddings are saved as numpy arrays along
with index mappings for reproducible results.

Usage:
    python scripts/generate_embeddings.py [OPTIONS]

Examples:
    # Basic usage with default settings
    python scripts/generate_embeddings.py

    # Use a different model
    python scripts/generate_embeddings.py --model sentence-transformers/all-mpnet-base-v2

    # Specify custom data directory and batch size
    python scripts/generate_embeddings.py --data-dir data/processed --batch-size 128

    # Force CPU usage
    python scripts/generate_embeddings.py --device cpu

    # Process only specific splits
    python scripts/generate_embeddings.py --splits train val
"""

import argparse
import os
import sys
import time
from pathlib import Path
import pandas as pd
import numpy as np

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.embedder import TransactionEmbedder, create_embedder
from src.preprocessing import preprocess_for_embedding

import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate embeddings for transaction categorization datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # Input/output paths
    parser.add_argument(
        '--data-dir',
        type=str,
        default='data/processed',
        help='Directory containing processed CSV files (default: data/processed)'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='models/embeddings',
        help='Directory to save embeddings (default: models/embeddings)'
    )
    
    # Model configuration
    parser.add_argument(
        '--model',
        type=str,
        default='sentence-transformers/all-MiniLM-L6-v2',
        choices=[
            'sentence-transformers/all-MiniLM-L6-v2',
            'sentence-transformers/all-mpnet-base-v2',
            'sentence-transformers/all-distilroberta-v1',
            'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
        ],
        help='Sentence-transformers model to use (default: all-MiniLM-L6-v2)'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        choices=['auto', 'cpu', 'cuda', 'mps'],
        default='auto',
        help='Device to use for embedding generation (default: auto)'
    )
    
    # Processing parameters
    parser.add_argument(
        '--batch-size',
        type=int,
        default=None,
        help='Batch size for embedding generation (auto if not specified)'
    )
    
    parser.add_argument(
        '--text-column',
        type=str,
        default='transaction_details_cleaned',
        help='Column name containing text to embed (default: transaction_details_cleaned)'
    )
    
    parser.add_argument(
        '--splits',
        nargs='+',
        default=['train', 'val', 'test'],
        choices=['train', 'val', 'test'],
        help='Data splits to process (default: train val test)'
    )
    
    # Processing options
    parser.add_argument(
        '--preprocess',
        action='store_true',
        help='Apply additional preprocessing for embedding'
    )
    
    parser.add_argument(
        '--normalize',
        action='store_true',
        default=True,
        help='Normalize embeddings to unit vectors (default: True)'
    )
    
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Overwrite existing embedding files'
    )
    
    # Verbosity
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Reduce output verbosity'
    )
    
    return parser.parse_args()


def check_input_files(data_dir: str, splits: list) -> dict:
    """
    Check that required input files exist.
    
    Args:
        data_dir: Directory containing CSV files
        splits: List of splits to check
        
    Returns:
        Dictionary mapping split names to file paths
    """
    file_paths = {}
    missing_files = []
    
    for split in splits:
        file_path = os.path.join(data_dir, f"{split}.csv")
        if os.path.exists(file_path):
            file_paths[split] = file_path
            logger.info(f"Found {split} data: {file_path}")
        else:
            missing_files.append(file_path)
    
    if missing_files:
        logger.error(f"Missing required files: {missing_files}")
        sys.exit(1)
    
    return file_paths


def load_and_preprocess_data(file_path: str, 
                           text_column: str,
                           apply_preprocessing: bool = False) -> pd.DataFrame:
    """
    Load CSV data and optionally apply preprocessing.
    
    Args:
        file_path: Path to CSV file
        text_column: Name of text column
        apply_preprocessing: Whether to apply additional preprocessing
        
    Returns:
        Loaded and optionally preprocessed DataFrame
    """
    logger.info(f"Loading data from: {file_path}")
    df = pd.read_csv(file_path)
    
    logger.info(f"Loaded {len(df)} rows")
    
    # Check if text column exists
    if text_column not in df.columns:
        # Try alternative column names
        alt_columns = ['transaction_details', 'clean_text', 'text']
        for alt_col in alt_columns:
            if alt_col in df.columns:
                logger.warning(f"Column '{text_column}' not found, using '{alt_col}' instead")
                text_column = alt_col
                break
        else:
            logger.error(f"No suitable text column found. Available columns: {df.columns.tolist()}")
            sys.exit(1)
    
    # Apply additional preprocessing if requested
    if apply_preprocessing:
        logger.info("Applying additional preprocessing for embedding...")
        df[text_column] = df[text_column].apply(
            lambda x: preprocess_for_embedding(x) if pd.notna(x) else ""
        )
    
    # Handle missing values
    original_missing = df[text_column].isna().sum()
    if original_missing > 0:
        logger.warning(f"Found {original_missing} missing values in text column, filling with empty strings")
        df[text_column] = df[text_column].fillna("")
    
    # Log text statistics
    text_lengths = df[text_column].str.len()
    logger.info(f"Text length statistics:")
    logger.info(f"  Mean: {text_lengths.mean():.1f}")
    logger.info(f"  Median: {text_lengths.median():.1f}")
    logger.info(f"  Max: {text_lengths.max()}")
    logger.info(f"  Empty texts: {(text_lengths == 0).sum()}")
    
    return df


def generate_embeddings_for_split(embedder: TransactionEmbedder,
                                df: pd.DataFrame,
                                split_name: str,
                                output_dir: str,
                                text_column: str,
                                batch_size: int = None,
                                overwrite: bool = False) -> tuple:
    """
    Generate embeddings for a single data split.
    
    Args:
        embedder: TransactionEmbedder instance
        df: DataFrame containing the data
        split_name: Name of the split (train/val/test)
        output_dir: Output directory for embeddings
        text_column: Name of text column
        batch_size: Batch size for processing
        overwrite: Whether to overwrite existing files
        
    Returns:
        Tuple of (embeddings_path, index_path, processing_time)
    """
    # Define output paths
    embeddings_path = os.path.join(output_dir, f"{split_name}_embeddings.npy")
    index_path = os.path.join(output_dir, f"{split_name}_index.csv")
    
    # Check if files already exist
    if not overwrite and os.path.exists(embeddings_path):
        logger.info(f"Embeddings for {split_name} already exist at {embeddings_path}")
        logger.info("Use --overwrite to regenerate")
        return embeddings_path, index_path, 0
    
    logger.info(f"Generating embeddings for {split_name} split ({len(df)} samples)")
    
    # Record start time
    start_time = time.time()
    
    # Generate embeddings
    try:
        embeddings, index_map = embedder.embed_and_save(
            df=df,
            output_path=embeddings_path,
            text_column=text_column,
            batch_size=batch_size,
            save_index=True
        )
        
        processing_time = time.time() - start_time
        
        logger.info(f"Successfully generated embeddings for {split_name}")
        logger.info(f"  Processing time: {processing_time:.2f} seconds")
        logger.info(f"  Embeddings shape: {embeddings.shape}")
        logger.info(f"  Embeddings saved to: {embeddings_path}")
        logger.info(f"  Index mapping saved to: {index_path}")
        
        return embeddings_path, index_path, processing_time
        
    except Exception as e:
        logger.error(f"Failed to generate embeddings for {split_name}: {e}")
        raise


def main():
    """Main function to generate embeddings for all specified splits."""
    args = parse_args()
    
    # Set logging level
    if args.quiet:
        logging.getLogger().setLevel(logging.WARNING)
    
    logger.info("Starting embedding generation")
    logger.info(f"Configuration:")
    logger.info(f"  Model: {args.model}")
    logger.info(f"  Device: {args.device}")
    logger.info(f"  Data directory: {args.data_dir}")
    logger.info(f"  Output directory: {args.output_dir}")
    logger.info(f"  Splits: {args.splits}")
    logger.info(f"  Batch size: {args.batch_size}")
    logger.info(f"  Text column: {args.text_column}")
    logger.info(f"  Preprocessing: {args.preprocess}")
    logger.info(f"  Normalize embeddings: {args.normalize}")
    
    # Check input files
    file_paths = check_input_files(args.data_dir, args.splits)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    logger.info(f"Output directory: {args.output_dir}")
    
    # Create embedder
    device = None if args.device == 'auto' else args.device
    logger.info(f"Initializing embedder with model: {args.model}")
    
    try:
        embedder = TransactionEmbedder(
            model_name=args.model,
            device=device,
            normalize_embeddings=args.normalize
        )
        
        # Log model information
        model_info = embedder.get_model_info()
        logger.info(f"Model information:")
        for key, value in model_info.items():
            logger.info(f"  {key}: {value}")
            
    except Exception as e:
        logger.error(f"Failed to initialize embedder: {e}")
        logger.error("Make sure sentence-transformers is installed: pip install sentence-transformers")
        sys.exit(1)
    
    # Process each split
    total_start_time = time.time()
    results = []
    
    for split_name in args.splits:
        file_path = file_paths[split_name]
        
        try:
            # Load and preprocess data
            df = load_and_preprocess_data(
                file_path, 
                args.text_column, 
                args.preprocess
            )
            
            # Generate embeddings
            embeddings_path, index_path, processing_time = generate_embeddings_for_split(
                embedder=embedder,
                df=df,
                split_name=split_name,
                output_dir=args.output_dir,
                text_column=args.text_column,
                batch_size=args.batch_size,
                overwrite=args.overwrite
            )
            
            results.append({
                'split': split_name,
                'samples': len(df),
                'embeddings_path': embeddings_path,
                'index_path': index_path,
                'processing_time': processing_time
            })
            
        except Exception as e:
            logger.error(f"Failed to process {split_name}: {e}")
            continue
    
    total_time = time.time() - total_start_time
    
    # Summary
    logger.info("Embedding generation completed!")
    logger.info(f"Total processing time: {total_time:.2f} seconds")
    logger.info("Results summary:")
    
    total_samples = 0
    for result in results:
        logger.info(f"  {result['split']:5s}: {result['samples']:,} samples in {result['processing_time']:.2f}s")
        total_samples += result['samples']
    
    logger.info(f"Total samples processed: {total_samples:,}")
    
    # Save processing summary
    summary_path = os.path.join(args.output_dir, "embedding_generation_summary.csv")
    summary_df = pd.DataFrame(results)
    summary_df.to_csv(summary_path, index=False)
    logger.info(f"Processing summary saved to: {summary_path}")
    
    logger.info("All embeddings generated successfully!")


if __name__ == "__main__":
    main()