"""
Transaction Embedder using Sentence-BERT for semantic representation.

This module provides a wrapper around sentence-transformers to generate
embeddings for transaction narrations with batch processing and normalization.
"""

import os
import numpy as np
import pandas as pd
from typing import List, Union, Optional, Tuple
from sentence_transformers import SentenceTransformer
import torch
from tqdm import tqdm
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TransactionEmbedder:
    """
    Wrapper class for generating embeddings from transaction narrations using Sentence-BERT.
    
    Supports batch processing, GPU acceleration, and normalized embeddings for cosine similarity.
    """
    
    def __init__(self, 
                 model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 device: Optional[str] = None,
                 normalize_embeddings: bool = True):
        """
        Initialize the Transaction Embedder.
        
        Args:
            model_name: Name of the sentence-transformers model to use
                       Options:
                       - "sentence-transformers/all-MiniLM-L6-v2" (fast, good quality)
                       - "sentence-transformers/all-mpnet-base-v2" (higher quality, slower)
            device: Device to use ('cpu', 'cuda', 'mps'). If None, auto-detects
            normalize_embeddings: Whether to normalize embeddings to unit vectors
        """
        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings
        
        # Auto-detect device if not specified
        if device is None:
            if torch.cuda.is_available():
                device = 'cuda'
            elif torch.backends.mps.is_available():
                device = 'mps' 
            else:
                device = 'cpu'
        
        self.device = device
        logger.info(f"Initializing TransactionEmbedder with model: {model_name} on device: {device}")
        
        # Load the model
        try:
            self.model = SentenceTransformer(model_name, device=device)
            logger.info(f"Successfully loaded model: {model_name}")
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            raise
        
        # Get embedding dimension
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        logger.info(f"Embedding dimension: {self.embedding_dim}")
    
    def embed_batch(self, 
                   texts: List[str], 
                   batch_size: int = None,
                   show_progress: bool = True) -> np.ndarray:
        """
        Generate embeddings for a batch of texts.
        
        Args:
            texts: List of text strings to embed
            batch_size: Batch size for processing. If None, uses recommended default
            show_progress: Whether to show progress bar
            
        Returns:
            numpy array of embeddings with shape (len(texts), embedding_dim)
        """
        if not texts:
            return np.empty((0, self.embedding_dim))
        
        # Set default batch size based on device
        if batch_size is None:
            if self.device == 'cuda':
                batch_size = 256  # Higher batch size for GPU
            else:
                batch_size = 64   # Conservative batch size for CPU
        
        logger.info(f"Generating embeddings for {len(texts)} texts with batch size {batch_size}")
        
        try:
            # Generate embeddings with progress bar
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=show_progress,
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True
            )
            
            logger.info(f"Generated embeddings shape: {embeddings.shape}")
            return embeddings
            
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise
    
    def embed_dataframe(self, 
                       df: pd.DataFrame,
                       text_column: str = 'transaction_details_cleaned',
                       batch_size: int = None,
                       show_progress: bool = True) -> Tuple[np.ndarray, pd.DataFrame]:
        """
        Generate embeddings for texts in a DataFrame.
        
        Args:
            df: DataFrame containing transaction data
            text_column: Name of column containing text to embed
            batch_size: Batch size for processing
            show_progress: Whether to show progress bar
            
        Returns:
            Tuple of (embeddings array, index mapping DataFrame)
        """
        if text_column not in df.columns:
            raise ValueError(f"Column '{text_column}' not found in DataFrame")
        
        # Extract texts, handling missing values
        texts = df[text_column].fillna('').astype(str).tolist()
        
        # Generate embeddings
        embeddings = self.embed_batch(texts, batch_size, show_progress)
        
        # Create index mapping
        index_map = pd.DataFrame({
            'embedding_index': range(len(df)),
            'original_index': df.index.tolist(),
            'text_length': [len(text) for text in texts],
            'is_empty': [len(text.strip()) == 0 for text in texts]
        })
        
        return embeddings, index_map
    
    def save_embeddings(self, 
                       embeddings: np.ndarray,
                       output_path: str,
                       index_map: Optional[pd.DataFrame] = None,
                       index_path: Optional[str] = None):
        """
        Save embeddings and optional index mapping to files.
        
        Args:
            embeddings: Numpy array of embeddings
            output_path: Path to save embeddings (.npy file)
            index_map: Optional DataFrame with index mapping
            index_path: Optional path to save index mapping (.csv file)
        """
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Save embeddings
        np.save(output_path, embeddings)
        logger.info(f"Saved embeddings to: {output_path}")
        logger.info(f"Embeddings shape: {embeddings.shape}")
        
        # Save index mapping if provided
        if index_map is not None:
            if index_path is None:
                # Generate index path from embeddings path
                base_path = output_path.replace('.npy', '')
                index_path = f"{base_path}_index.csv"
            
            os.makedirs(os.path.dirname(index_path), exist_ok=True)
            index_map.to_csv(index_path, index=False)
            logger.info(f"Saved index mapping to: {index_path}")
    
    def load_embeddings(self, embeddings_path: str, index_path: Optional[str] = None) -> Tuple[np.ndarray, Optional[pd.DataFrame]]:
        """
        Load embeddings and optional index mapping from files.
        
        Args:
            embeddings_path: Path to embeddings (.npy file)
            index_path: Optional path to index mapping (.csv file)
            
        Returns:
            Tuple of (embeddings array, index mapping DataFrame or None)
        """
        # Load embeddings
        embeddings = np.load(embeddings_path)
        logger.info(f"Loaded embeddings from: {embeddings_path}")
        logger.info(f"Embeddings shape: {embeddings.shape}")
        
        # Load index mapping if path provided
        index_map = None
        if index_path and os.path.exists(index_path):
            index_map = pd.read_csv(index_path)
            logger.info(f"Loaded index mapping from: {index_path}")
        
        return embeddings, index_map
    
    def embed_and_save(self,
                      df: pd.DataFrame,
                      output_path: str,
                      text_column: str = 'transaction_details_cleaned',
                      batch_size: int = None,
                      save_index: bool = True) -> Tuple[np.ndarray, pd.DataFrame]:
        """
        Complete pipeline: embed DataFrame and save results.
        
        Args:
            df: DataFrame containing transaction data
            output_path: Path to save embeddings (.npy file)
            text_column: Name of column containing text to embed
            batch_size: Batch size for processing
            save_index: Whether to save index mapping
            
        Returns:
            Tuple of (embeddings array, index mapping DataFrame)
        """
        # Generate embeddings
        embeddings, index_map = self.embed_dataframe(df, text_column, batch_size)
        
        # Save results
        if save_index:
            self.save_embeddings(embeddings, output_path, index_map)
        else:
            self.save_embeddings(embeddings, output_path)
        
        return embeddings, index_map
    
    def compute_similarity(self, 
                          embeddings1: np.ndarray, 
                          embeddings2: np.ndarray = None) -> np.ndarray:
        """
        Compute cosine similarity between embeddings.
        
        Args:
            embeddings1: First set of embeddings
            embeddings2: Second set of embeddings. If None, computes self-similarity
            
        Returns:
            Similarity matrix
        """
        if embeddings2 is None:
            embeddings2 = embeddings1
        
        # Ensure embeddings are normalized for cosine similarity
        if not self.normalize_embeddings:
            embeddings1 = embeddings1 / np.linalg.norm(embeddings1, axis=1, keepdims=True)
            embeddings2 = embeddings2 / np.linalg.norm(embeddings2, axis=1, keepdims=True)
        
        # Compute cosine similarity
        similarity = np.dot(embeddings1, embeddings2.T)
        return similarity
    
    def find_similar_transactions(self,
                                query_embedding: np.ndarray,
                                candidate_embeddings: np.ndarray,
                                top_k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        Find most similar transactions to a query.
        
        Args:
            query_embedding: Query embedding (1D array)
            candidate_embeddings: Candidate embeddings (2D array)
            top_k: Number of top similar transactions to return
            
        Returns:
            Tuple of (similarity scores, indices of most similar transactions)
        """
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        # Compute similarities
        similarities = self.compute_similarity(query_embedding, candidate_embeddings)[0]
        
        # Get top-k most similar
        top_indices = np.argsort(similarities)[::-1][:top_k]
        top_scores = similarities[top_indices]
        
        return top_scores, top_indices
    
    def get_model_info(self) -> dict:
        """Get information about the loaded model."""
        return {
            'model_name': self.model_name,
            'device': self.device,
            'embedding_dim': self.embedding_dim,
            'normalize_embeddings': self.normalize_embeddings,
            'max_seq_length': getattr(self.model, 'max_seq_length', 'Unknown')
        }


# Convenience functions for common use cases
def create_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2", 
                   device: Optional[str] = None) -> TransactionEmbedder:
    """
    Create a TransactionEmbedder with default settings.
    
    Args:
        model_name: Name of the sentence-transformers model
        device: Device to use. If None, auto-detects
        
    Returns:
        Configured TransactionEmbedder instance
    """
    return TransactionEmbedder(model_name=model_name, device=device)


def embed_csv_file(csv_path: str,
                  output_path: str,
                  text_column: str = 'transaction_details_cleaned',
                  model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                  batch_size: int = None) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Convenience function to embed a CSV file and save results.
    
    Args:
        csv_path: Path to CSV file
        output_path: Path to save embeddings
        text_column: Column containing text to embed
        model_name: Sentence-transformers model name
        batch_size: Batch size for processing
        
    Returns:
        Tuple of (embeddings array, index mapping DataFrame)
    """
    # Load data
    df = pd.read_csv(csv_path)
    
    # Create embedder
    embedder = create_embedder(model_name)
    
    # Generate and save embeddings
    return embedder.embed_and_save(df, output_path, text_column, batch_size)


if __name__ == "__main__":
    # Example usage
    print("Transaction Embedder - Example Usage")
    print("=" * 50)
    
    # Create embedder
    embedder = create_embedder()
    print(f"Model info: {embedder.get_model_info()}")
    
    # Example texts
    sample_texts = [
        "transfer from indiaforensic services",
        "national electronic fund transfer",
        "cash deposit noida transaction point",
        "federal internal fund transfer",
        "immediate payment service outward"
    ]
    
    # Generate embeddings
    print(f"\nGenerating embeddings for {len(sample_texts)} sample texts...")
    embeddings = embedder.embed_batch(sample_texts)
    print(f"Generated embeddings shape: {embeddings.shape}")
    
    # Compute similarity matrix
    similarities = embedder.compute_similarity(embeddings)
    print(f"Similarity matrix shape: {similarities.shape}")
    
    print("\nExample completed successfully!")