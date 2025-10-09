"# Smart Transaction Categorization & Insights
## Project Structure: `txn-categorizer`

```
txn-categorizer/
│
├── README.md
├── requirements.txt
├── setup.py
├── .gitignore
├── LICENSE
│
├── data/
│   ├── raw/
│   │   ├── transactions.csv              # Raw dataset from Kaggle
│   │   └── README.md                     # Data source documentation
│   ├── processed/
│   │   ├── train.csv
│   │   ├── val.csv
│   │   ├── test.csv
│   │   └── category_mapping.json
│   └── sample/
│       ├── sample_transactions.csv       # Sample for quick testing
│       └── annotated_examples.csv        # 50 labeled examples
│
├── scripts/
│   ├── download_data.py                  # Download Kaggle dataset
│   ├── preprocess_data.py                # Clean and prepare data
│   ├── annotate_sample.py                # Interactive annotation tool
│   ├── generate_synthetic.py             # Generate synthetic transactions
│   └── setup_database.py                 # Initialize SQL database
│
├── notebooks/
│   ├── 01_data_exploration.ipynb         # EDA and statistics
│   ├── 02_preprocessing.ipynb            # Text preprocessing experiments
│   ├── 03_model_training.ipynb           # Training experiments
│   ├── 04_evaluation.ipynb               # Model evaluation & metrics
│   └── 05_embeddings_analysis.ipynb      # FAISS and semantic search
│
├── src/
│   ├── __init__.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py                    # PyTorch Dataset classes
│   │   ├── preprocessing.py              # Text cleaning utilities
│   │   └── augmentation.py               # Data augmentation
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── classifier.py                 # Transformer classifier
│   │   ├── embedder.py                   # Embedding model
│   │   └── config.py                     # Model configurations
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py                    # Training loop
│   │   ├── metrics.py                    # Evaluation metrics
│   │   └── callbacks.py                  # Training callbacks
│   │
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── predictor.py                  # Inference engine
│   │   ├── explainer.py                  # Explanation generation
│   │   └── semantic_search.py            # FAISS search
│   │
│   ├── database/
│   │   ├── __init__.py
│   │   ├── schema.sql                    # Database schema
│   │   ├── queries.py                    # SQL query templates
│   │   └── connection.py                 # Database connection
│   │
│   └── utils/
│       ├── __init__.py
│       ├── logger.py                     # Logging configuration
│       ├── config.py                     # Global config
│       └── helpers.py                    # Utility functions
│
├── api/
│   ├── __init__.py
│   ├── main.py                           # FastAPI application
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── categorize.py                 # Categorization endpoints
│   │   ├── search.py                     # Semantic search endpoints
│   │   └── health.py                     # Health check
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── request.py                    # Request models
│   │   └── response.py                   # Response models
│   └── middleware/
│       ├── __init__.py
│       └── error_handler.py              # Error handling
│
├── streamlit_app/
│   ├── app.py                            # Main Streamlit application
│   ├── pages/
│   │   ├── 1_Upload_Categorize.py        # Upload and categorize
│   │   ├── 2_Search_Similar.py           # Semantic search
│   │   ├── 3_Analytics.py                # Visualizations
│   │   └── 4_Model_Info.py               # Model performance
│   ├── components/
│   │   ├── __init__.py
│   │   ├── upload_handler.py             # File upload component
│   │   ├── visualizations.py             # Chart components
│   │   └── export_handler.py             # Export functionality
│   └── assets/
│       ├── styles.css                    # Custom styling
│       └── logo.png                      # Application logo
│
├── models/
│   ├── checkpoints/                      # Saved model checkpoints
│   ├── embeddings/                       # FAISS indices
│   └── exports/                          # Exported models (ONNX)
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py                       # Pytest configuration
│   ├── test_data/
│   │   ├── test_preprocessing.py
│   │   └── test_dataset.py
│   ├── test_models/
│   │   ├── test_classifier.py
│   │   └── test_embedder.py
│   ├── test_inference/
│   │   ├── test_predictor.py
│   │   └── test_semantic_search.py
│   └── test_api/
│       ├── test_routes.py
│       └── test_integration.py
│
├── configs/
│   ├── model_config.yaml                 # Model hyperparameters
│   ├── training_config.yaml              # Training settings
│   ├── api_config.yaml                   # API configuration
│   └── database_config.yaml              # Database settings
│
├── docs/
│   ├── architecture.md                   # System architecture
│   ├── api_documentation.md              # API docs
│   ├── model_card.md                     # Model information
│   ├── deployment.md                     # Deployment guide
│   └── demo_video_script.md              # Video demonstration script
│
├── docker/
│   ├── Dockerfile                        # Main Dockerfile
│   ├── docker-compose.yml                # Docker Compose setup
│   └── .dockerignore
│
└── .github/
    └── workflows/
        ├── tests.yml                     # CI/CD testing
        └── deploy.yml                    # Deployment workflow
```

## Key Components Overview

### 1. **Data Pipeline** (`data/`, `scripts/`)
- Download and preprocess Kaggle transaction dataset
- Synthetic data generation for augmentation
- Train/validation/test split with stratification
- Interactive annotation tool for sample labeling

### 2. **Model Architecture** (`src/models/`)
- Fine-tuned transformer (DistilBERT/BERT-base)
- Custom classification head
- Embedding model for semantic search
- Configuration management for reproducibility

### 3. **Training Pipeline** (`src/training/`, `notebooks/`)
- PyTorch training loop with mixed precision
- Custom metrics (F1, accuracy, confusion matrix)
- Early stopping and model checkpointing
- Comprehensive evaluation notebooks

### 4. **Inference Engine** (`src/inference/`)
- Real-time prediction with confidence scores
- FAISS-based semantic search for similar transactions
- Explainability through nearest neighbor examples
- Confidence-based fallback mechanism

### 5. **REST API** (`api/`)
- FastAPI endpoints for categorization
- Batch processing support
- Semantic search functionality
- Swagger/OpenAPI documentation

### 6. **Database Integration** (`src/database/`)
- SQL schema for transactions and categories
- Optimized queries for analytics
- Connection pooling
- Migration scripts

### 7. **Streamlit UI** (`streamlit_app/`)
- Professional multi-page application
- CSV upload and bulk categorization
- Interactive visualizations (category distribution, confidence plots)
- Export to SQL/CSV functionality
- Semantic search interface
- Model performance dashboard

### 8. **Testing** (`tests/`)
- Unit tests for all components
- Integration tests for API
- Test fixtures and mock data
- 90%+ code coverage target

### 9. **Documentation** (`docs/`)
- Architecture diagrams
- API documentation
- Model card with performance metrics
- Deployment instructions
- Demo video script" 
