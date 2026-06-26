# src/config.py
import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

class Config:
    """System configuration class"""
    
    # Paths
    BASE_DIR = Path(__file__).parent.parent
    DATA_DIR = BASE_DIR / "data"
    CORPUS_DIR = DATA_DIR / "corpus"
    VECTOR_STORE_DIR = DATA_DIR / "vector_store"
    
    # Create directories
    for dir_path in [DATA_DIR, CORPUS_DIR, VECTOR_STORE_DIR]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # Embedding
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))
    
    # Chunking
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
    
    # Retrieval
    TOP_K_DENSE = int(os.getenv("TOP_K_DENSE", "20"))
    TOP_K_SPARSE = int(os.getenv("TOP_K_SPARSE", "20"))
    TOP_K_RERANK = int(os.getenv("TOP_K_RERANK", "5"))
    
    # Reranker
    RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    
    # LLM - Ollama (本地)
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    GENERATOR_MODEL = os.getenv("GENERATOR_MODEL", "phi")
    SAFETY_MODEL = os.getenv("SAFETY_MODEL", "mistral")
    
    # Safety
    MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")