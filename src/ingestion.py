# src/ingestion.py
import hashlib
import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from .config import Config
from .schemas import Chunk

class IngestionPipeline:
    """
    Ingestion pipeline: chunking, embedding generation, vector store persistence
    
    Chunk size: 512 tokens with 50 token overlap
    - 512 tokens provides enough context for meaningful answers
    - Overlap prevents information loss at chunk boundaries
    - ~10% overlap is standard practice for RAG systems
    """
    
    def __init__(self):
        self.model = SentenceTransformer(Config.EMBEDDING_MODEL)
        self.chunk_size = Config.CHUNK_SIZE
        self.overlap = Config.CHUNK_OVERLAP
    
    def chunk_document(self, text: str, doc_id: str, metadata: dict):
        """Split document into overlapping chunks"""
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk_id = hashlib.md5(f"{doc_id}_{start}_{end}".encode()).hexdigest()[:16]
            chunks.append(Chunk(
                id=chunk_id,
                text=text[start:end],
                metadata={**metadata, "doc_id": doc_id, "start": start, "end": end}
            ))
            start += self.chunk_size - self.overlap
        return chunks
    
    def ingest(self, corpus_path: Path):
        """Ingest entire corpus"""
        all_chunks = []
        embeddings = []
        
        for f in corpus_path.glob("*"):
            with open(f, 'r', encoding='utf-8') as file:
                data = json.load(file)
                chunks = self.chunk_document(
                    data['text'], 
                    f.stem, 
                    data.get('metadata', {})
                )
                all_chunks.extend(chunks)
                embeddings.append(self.model.encode([c.text for c in chunks]))
        
        if not all_chunks:
            print("⚠️ No documents found in corpus!")
            return
        
        embeddings = np.vstack(embeddings)
        index = faiss.IndexFlatL2(embeddings.shape[1])
        index.add(embeddings.astype('float32'))
        
        faiss.write_index(index, str(Config.VECTOR_STORE_DIR / "index.bin"))
        with open(Config.VECTOR_STORE_DIR / "chunks.json", 'w', encoding='utf-8') as f:
            json.dump({c.id: c.dict() for c in all_chunks}, f, ensure_ascii=False, indent=2)
        
        print(f"✅ Ingested {len(all_chunks)} chunks from {len(list(corpus_path.glob('*')))} documents")