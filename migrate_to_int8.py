#!/usr/bin/env python3
"""
INT8 Migration Script - Clean and Re-embed with multilingual-e5-small
"""

import os
from redis_vector_store import RedisVectorStore
from advanced_rag import redis_client, REDIS_AVAILABLE
from loguru import logger

def migrate_to_int8():
    """Complete migration to INT8 quantized model"""
    
    if not REDIS_AVAILABLE:
        logger.error("❌ Redis not available - cannot migrate")
        return
    
    logger.info("🚀 Starting INT8 migration...")
    
    # Step 1: Get old vector count
    try:
        old_count = redis_client.execute_command('FT.INFO', 'kb_index')[7]
        logger.info(f"📊 Old vector count: {old_count}")
    except:
        old_count = 0
        logger.info("📊 No existing index found")
    
    # Step 2: Delete old vectors
    logger.info("🗑️ Deleting old vectors...")
    redis_client.flushdb()
    logger.info("✅ Old vectors deleted")
    
    # Step 3: Create new index
    logger.info("🔧 Creating new index...")
    vector_store = RedisVectorStore()
    vector_store.create_index()
    
    # Step 4: Re-embed documents
    logger.info("🔄 Re-embedding documents with INT8 model...")
    data_file = "data/documents/edmonds.txt"
    
    if os.path.exists(data_file):
        vector_store.ingest_single_file(data_file)
        logger.info("✅ Documents re-embedded")
    else:
        logger.error(f"❌ Data file not found: {data_file}")
        return
    
    # Step 5: Verify new count
    try:
        new_count = redis_client.execute_command('FT.INFO', 'kb_index')[7]
        logger.info(f"📊 New vector count: {new_count}")
        
        if new_count > 0:
            logger.info("✅ Migration completed successfully!")
        else:
            logger.error("❌ Migration failed - no vectors found")
    except Exception as e:
        logger.error(f"❌ Could not verify count: {e}")

if __name__ == "__main__":
    migrate_to_int8()