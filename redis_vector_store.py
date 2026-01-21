from embedding_model import EMBED_MODEL
import redis
import numpy as np
import json
import os
from typing import List, Dict, Any
from loguru import logger

class RedisVectorStore:
    def __init__(self):
        # Use existing redis_client from advanced_rag.py
        from advanced_rag import redis_client, REDIS_AVAILABLE
        if not REDIS_AVAILABLE or redis_client is None:
            logger.warning("Redis not available - using fallback mode")
            self.redis_client = None
        else:
            self.redis_client = redis_client
        # Use global embedding model - no local model loading
        self.index_name = "kb_index"
        self.prefix = "kb:"
        
    def create_index(self):
        """Create Redis vector index with HNSW"""
        try:
            # Drop existing index
            try:
                self.redis_client.execute_command('FT.DROPINDEX', self.index_name)
            except:
                pass
            
            # Create new index
            self.redis_client.execute_command(
                'FT.CREATE', self.index_name,
                'ON', 'HASH',
                'PREFIX', '1', self.prefix,
                'SCHEMA',
                'type', 'TAG',
                'text', 'TEXT',
                'embedding', 'VECTOR', 'HNSW', '6',
                'TYPE', 'FLOAT32',
                'DIM', '384',
                'DISTANCE_METRIC', 'COSINE'
            )
            logger.info("✅ Redis vector index created")
        except Exception as e:
            logger.error(f"❌ Index creation failed: {e}")
    
    def ingest_single_file(self, file_path: str):
        """Ingest single edmonds.txt file"""
        if not os.path.exists(file_path):
            logger.error(f"❌ File not found: {file_path}")
            return
        
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        filename = os.path.basename(file_path)
        chunks = self._chunk_text(content, 400)
        
        for i, chunk in enumerate(chunks):
            embedding = EMBED_MODEL.encode(chunk, normalize_embeddings=True)
            key = f"{self.prefix}{filename}:{i}"
            self.redis_client.hset(key, mapping={
                'type': 'doc',
                'text': chunk,
                'embedding': embedding.astype(np.float32).tobytes()
            })
        
        logger.info(f"✅ Ingested {filename}: {len(chunks)} chunks")
    
    def search(self, query_embedding, top_k: int = 1) -> List[Dict[str, Any]]:
        """Vector search with Redis - accepts pre-computed embedding"""
        if not self.redis_client:
            logger.warning("Redis not available - returning empty results")
            return []
        
        try:
            # Use provided embedding directly
            query_bytes = np.array(query_embedding).astype(np.float32).tobytes()
            
            # Search
            results = self.redis_client.execute_command(
                'FT.SEARCH', self.index_name,
                f'*=>[KNN {top_k} @embedding $query_vec]',
                'PARAMS', '2', 'query_vec', query_bytes,
                'RETURN', '2', 'text', '__embedding_score',
                'DIALECT', '2'
            )
            
            # Parse results
            chunks = []
            if len(results) > 1:
                for i in range(1, len(results), 2):
                    doc_id = results[i].decode('utf-8')
                    fields = results[i + 1]
                    
                    text = None
                    score = 0.0
                    
                    for j in range(0, len(fields), 2):
                        field_name = fields[j].decode('utf-8')
                        field_value = fields[j + 1]
                        
                        if field_name == 'text':
                            text = field_value.decode('utf-8')
                        elif field_name == '__embedding_score':
                            score = 1.0 - float(field_value.decode('utf-8'))  # Convert distance to similarity
                    
                    if text:
                        chunks.append({
                            'content': text,
                            'score': score,
                            'chunk_id': doc_id
                        })
            
            return chunks
        except Exception as e:
            logger.error(f"Redis search failed: {e}")
            return []
    
    def _chunk_text(self, text: str, words_per_chunk: int) -> List[str]:
        """Split text into chunks of ~400 words"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), words_per_chunk):
            chunk = ' '.join(words[i:i + words_per_chunk])
            chunks.append(chunk)
        
        return chunks