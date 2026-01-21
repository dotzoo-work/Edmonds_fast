#!/usr/bin/env python3
"""
Redis Vector Store Setup
Run this once to:
1. Create Redis vector index
2. Ingest all .txt files from /documents
"""

import os
from redis_vector_store import RedisVectorStore
from loguru import logger

def setup_redis_vector_store():
    """One-time setup for Redis vector store"""
    
    # Initialize Redis vector store
    redis_store = RedisVectorStore()
    
    # Create vector index
    logger.info("🔧 Creating Redis vector index...")
    redis_store.create_index()
    
    # Ingest edmonds.txt file
    edmonds_file = r"C:\Users\dotzo\Desktop\Edmonds-text backend\final_chatbot\backend\data\documents\edmonds.txt"
    logger.info(f"📄 Ingesting edmonds.txt from: {edmonds_file}")
    redis_store.ingest_single_file(edmonds_file)
    
    logger.info("✅ Redis vector store setup complete!")
    logger.info("🚀 Ready for lightning-fast retrieval!")

if __name__ == "__main__":
    setup_redis_vector_store()