# src/retrieval.py
import json
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from .config import Config
from .schemas import Chunk, RetrievalResult

class HybridRetriever:
    """
    Hybrid retriever: Dense (embedding) + Sparse (BM25) with Reciprocal Rank Fusion
    
    Dense retrieval captures semantic meaning
    Sparse retrieval captures exact keyword matches
    RRF combines both effectively
    """
    
    def __init__(self):
        self.embed_model = SentenceTransformer(Config.EMBEDDING_MODEL)
        self.index = faiss.read_index(str(Config.VECTOR_STORE_DIR / "index.bin"))
        
        with open(Config.VECTOR_STORE_DIR / "chunks.json", 'r', encoding='utf-8') as f:
            self.chunks = {cid: Chunk(**data) for cid, data in json.load(f).items()}
        
        self.chunk_ids = list(self.chunks.keys())
        tokenized = [self.chunks[cid].text.split() for cid in self.chunk_ids]
        self.bm25 = BM25Okapi(tokenized)
    
    def dense_search(self, query: str, k: int = 20):
        """Dense retrieval using embeddings"""
        q_emb = self.embed_model.encode([query])
        dist, idx = self.index.search(q_emb.astype('float32'), min(k, len(self.chunks)))
        return [(self.chunk_ids[i], 1.0/(1.0+dist[0][j])) for j, i in enumerate(idx[0]) if i < len(self.chunk_ids)]
    
    def sparse_search(self, query: str, k: int = 20):
        """Sparse retrieval using BM25"""
        scores = self.bm25.get_scores(query.split())
        top = np.argsort(scores)[-k:][::-1]
        return [(self.chunk_ids[i], float(scores[i])) for i in top if scores[i] > 0]
    
    def rrf_fusion(self, dense, sparse, k=60):
        """
        Reciprocal Rank Fusion (RRF)
        Formula: score = Σ 1/(k + rank)
        """
        scores = {}
        for rank, (cid, _) in enumerate(dense, 1):
            scores[cid] = scores.get(cid, 0) + 1.0/(k+rank)
        for rank, (cid, _) in enumerate(sparse, 1):
            scores[cid] = scores.get(cid, 0) + 1.0/(k+rank)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)
    
    def retrieve(self, query: str, top_k: int = 5):
        """Perform hybrid retrieval with RRF fusion"""
        dense = self.dense_search(query, Config.TOP_K_DENSE)
        sparse = self.sparse_search(query, Config.TOP_K_SPARSE)
        fused = self.rrf_fusion(dense, sparse)[:top_k]
        
        chunks = [self.chunks[cid] for cid, _ in fused if cid in self.chunks]
        return RetrievalResult(
            query=query,
            chunks=chunks,
            scores={cid: score for cid, score in fused if cid in self.chunks},
            dense_scores=dict(dense),
            sparse_scores=dict(sparse)
        )

class Reranker:
    """Cross-encoder reranking for more accurate relevance scoring"""
    
    def __init__(self):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(Config.RERANKER_MODEL)
    
    def rerank(self, query: str, result: RetrievalResult):
        """Re-rank using cross-encoder"""
        if not result.chunks:
            return result
        
        # Log scores before reranking
        print(f"   📊 Before rerank: {list(result.scores.values())[:3] if result.scores else []}")
        
        pairs = [[query, c.text] for c in result.chunks]
        scores = self.model.predict(pairs)
        ordered = sorted(zip(result.chunks, scores), key=lambda x: x[1], reverse=True)
        
        result.chunks = [c for c, _ in ordered]
        result.scores = {c.id: float(s) for c, s in ordered}
        result.reranked = True
        
        # Log scores after reranking
        print(f"   📊 After rerank: {list(result.scores.values())[:3] if result.scores else []}")
        
        return result