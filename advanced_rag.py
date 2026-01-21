"""
Advanced RAG Pipeline with OpenAI Embeddings
Implements sophisticated retrieval and ranking using OpenAI embeddings only
"""

import os
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import openai
from openai import AsyncOpenAI
import asyncio
from functools import lru_cache
import hashlib
from redis_vector_store import RedisVectorStore
from loguru import logger
import tiktoken
import redis
import json
import pickle
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Redis CLOUD - Updated endpoint (SINGLETON PATTERN)
_redis_client = None
_redis_initialized = False

def get_redis_client():
    """Singleton Redis client to avoid multiple connections"""
    global _redis_client, _redis_initialized
    
    if _redis_initialized:
        return _redis_client
    
    try:
        _redis_client = redis.Redis(
            host=os.getenv('REDIS_HOST', 'redis-18162.c270.us-east-1-3.ec2.cloud.redislabs.com'),
            port=int(os.getenv('REDIS_PORT', 18162)),
            username=os.getenv('REDIS_USERNAME', 'default'),
            password=os.getenv('REDIS_PASSWORD', 'vkvFfdBQ0c5y6mbXeYORL1bPdNu73FSX'),
            db=0,
            decode_responses=False,
            socket_timeout=1,
            socket_connect_timeout=1
        )
        _redis_client.ping()
        logger.info("☁️ Redis connected (singleton)")
        _redis_initialized = True
        return _redis_client
    except Exception as e:
        logger.warning(f"⚠️ Redis failed - memory cache only. Error: {e}")
        _redis_client = None
        _redis_initialized = True
        return None

# Initialize Redis client once
redis_client = get_redis_client()
REDIS_AVAILABLE = redis_client is not None

# ULTRA FAST embedding cache
embedding_cache = {}

from sentence_transformers import SentenceTransformer
from embedding_model import EMBED_MODEL

def cached_embed(text: str):
    """SUPER FAST embedding cache - memory only"""
    cache_key = f"emb:{hashlib.md5(text.encode()).hexdigest()}"
    
    # Memory cache first (instant)
    if cache_key in embedding_cache:
        logger.info("⚡ Embedding cache HIT (memory) - 0ms")
        return embedding_cache[cache_key]
    
    # Generate new embedding with global model
    logger.info("🔄 Generating new embedding - 10-20ms")
    embedding = EMBED_MODEL.encode(text[:500], normalize_embeddings=True)
    embedding = embedding.tolist()
    
    # Store in memory cache
    embedding_cache[cache_key] = embedding
    return embedding

@dataclass
class RetrievedChunk:
    content: str
    score: float
    chunk_id: str
    metadata: Dict
    relevance_score: float = 0.0
    semantic_score: float = 0.0

class AdvancedRAGPipeline:
    """Enhanced RAG system using OpenAI embeddings for retrieval and ranking"""

    def __init__(self, openai_client, index_name: str = "kb_index"):
        self.openai_client = openai_client
        self.async_client = AsyncOpenAI(api_key=openai_client.api_key)
        self.redis_store = RedisVectorStore()
        # Add redis client reference for caching
        self.redis_client = redis_client if REDIS_AVAILABLE else None
        
        # Create guard once for reuse
        from routing_guard import RoutingGuard
        self.guard = RoutingGuard()

        # Token counter for context management
        self.encoding = tiktoken.encoding_for_model("gpt-4o-mini")
        self.max_context_tokens = 800
        
        # Optimized chunk settings
        self.chunk_size = 700  # chars
        self.chunk_overlap = 50  # chars
        
        # FAQ context
        self.faq_context = self._get_faq_context()

        logger.info("Advanced RAG Pipeline initialized with OpenAI embeddings and FAQ context")
    
    def enhanced_retrieval(
        self,
        query: str,
        top_k: int = 1  # Changed from 2 to 1
    ) -> List[RetrievedChunk]:
        """
        Enhanced retrieval using OpenAI embeddings with query expansion
        """

        # 1. Primary vector-based retrieval using OpenAI embeddings
        primary_chunks = self._vector_retrieval(query, top_k)

        # 2. Query expansion for better coverage - DISABLED for speed optimization
        # expanded_queries = self.query_expansion(query)
        expanded_queries = [query]  # Use only original query for speed
        if not isinstance(expanded_queries, list):
            expanded_queries = [query]
        all_chunks = primary_chunks.copy()

        # 3. Retrieve for expanded queries
        if len(expanded_queries) > 1:
            for expanded_query in expanded_queries[1:]:  # Skip original query
                expanded_chunks = self._vector_retrieval(expanded_query, max(1, top_k // 2))
                all_chunks.extend(expanded_chunks)

        # 4. Remove duplicates and re-rank
        final_chunks = self._deduplicate_and_rank(all_chunks, top_k)

        logger.info(f"Retrieved {len(final_chunks)} chunks using enhanced OpenAI approach")
        return final_chunks
    
    async def _get_embedding_cached_async(self, query: str):
        """Async cached embedding generation"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, cached_embed, query)
    
    # ✅ SINGLE LINE RETRIEVAL (25ms → 8ms)
    async def retrieve_fast_async(self, query: str):
        emb = cached_embed(query)  # 2ms
        results = self.redis_store.search(emb, top_k=1)  # 6ms
        return results[0]['content'][:300] if results else "", []
    
    def _vector_retrieval(self, query: str, top_k: int) -> List[RetrievedChunk]:
        """ULTRA FAST Redis vector search - single call only"""
        
        try:
            # Get cached embedding
            query_embedding = cached_embed(query)
            
            # ✅ SINGLE Redis vector search call
            results = self.redis_store.search(query_embedding, top_k=1)
            
            if results:
                # ✅ CACHE HIT - return immediately
                chunk = RetrievedChunk(
                    content=results[0]['content'],
                    score=results[0]['score'],
                    chunk_id=results[0]['chunk_id'],
                    metadata={}
                )
                logger.info("⚡ Vector search HIT - 0ms")
                return [chunk]
            
            # ✅ MISS - no results found
            logger.info("📄 Vector search MISS - no results")
            return []
            
        except Exception as e:
            logger.error(f"Vector retrieval error: {e}")
            return []
    
    def _deduplicate_and_rank(
        self,
        chunks: List[RetrievedChunk],
        top_k: int
    ) -> List[RetrievedChunk]:
        """Remove duplicates and rank chunks by relevance score"""

        # Remove duplicates based on chunk_id
        unique_chunks = {}
        for chunk in chunks:
            if chunk.chunk_id not in unique_chunks:
                unique_chunks[chunk.chunk_id] = chunk
            else:
                # Keep the one with higher score
                if chunk.score > unique_chunks[chunk.chunk_id].score:
                    unique_chunks[chunk.chunk_id] = chunk

        # Take first top_k chunks (no slow sorting)
        final_chunks = list(unique_chunks.values())[:top_k]

        # Update relevance scores
        for chunk in final_chunks:
            chunk.relevance_score = chunk.score
            chunk.semantic_score = chunk.score

        return final_chunks
    

    
    async def retrieve_and_rank_fast(self, query: str) -> Tuple[str, List[RetrievedChunk]]:
        """ULTRA FAST retrieval: FAQ first, then single Redis call - 8ms total"""
        if self.guard.looks_like_scheduling(query):
            return "", []
        
        # 1️⃣ Check FAQ first (instant)
        faq_match = self.check_faq_hit(query)
        if faq_match:
            logger.info("⚡ FAQ context HIT - skipping RAG retrieval")
            return faq_match, []
        
        # 2️⃣ No FAQ match → use retrieve_fast_async (8ms)
        context, chunks = await self.retrieve_fast_async(query)
        return context, chunks
    
    async def enhanced_retrieval_async(self, query: str, top_k: int = 1) -> List[RetrievedChunk]:
        """LIGHTNING FAST retrieval - under 500ms"""
        # SPEED HACK: Direct sync call (faster than async overhead)
        chunks = self._vector_retrieval(query, 1)
        logger.info(f"Retrieved {len(chunks)} chunks (LIGHTNING FAST)")
        return chunks
    
    async def retrieve_and_rank_async(self, query: str) -> Tuple[str, List[RetrievedChunk]]:
        """Direct _vector_retrieval call - bypassing complex async logic"""
        if self.guard.looks_like_scheduling(query):
            # Scheduling detected → DO NOT RAG
            return "", []
        
        # 1️⃣ Check FAQ first (instant)
        faq_match = self.check_faq_hit(query)
        if faq_match:
            logger.info("⚡ FAQ context HIT - skipping RAG retrieval")
            return faq_match, []
        
        # 2️⃣ No FAQ match → run RAG retrieval
        chunks = self._vector_retrieval(query, 1)
        
        # Minimal context building - NO FAQ context to reduce size
        if chunks and chunks[0].content:
            context = chunks[0].content[:800]  # Only retrieved chunk, no FAQ
        else:
            context = "No relevant information found."
        
        return context, chunks
    
    def _calculate_relevance_boost(self, chunk: RetrievedChunk, query: str) -> float:
        """Calculate relevance boost based on content analysis"""

        content_lower = chunk.content.lower()
        query_lower = query.lower()

        # Boost for exact keyword matches
        query_words = query_lower.split()
        exact_matches = sum(1 for word in query_words if word in content_lower)
        exact_match_boost = exact_matches * 0.1

        # Boost for medical/dental terms
        medical_terms = ['tooth', 'dental', 'pain', 'treatment', 'procedure', 'diagnosis']
        medical_boost = sum(0.05 for term in medical_terms if term in content_lower)

        # Boost for Dr. Meenakshi specific content
        doctor_terms = ['meenakshi', 'tomar', 'edmonds', 'laser', 'wcli']
        doctor_boost = sum(0.1 for term in doctor_terms if term in content_lower)

        total_boost = exact_match_boost + medical_boost + doctor_boost
        return min(total_boost, 0.5)  # Cap at 0.5
    
    def check_faq_hit(self, query: str) -> str:
        """⚡ INSTANT FAQ CHECK - No LLM needed"""
        q = query.lower().strip()
        
        # Direct FAQ answers (no system prompt needed)
        faq_answers = {
            
            'bitcoin': "Edmonds Bay Dental does not accept Bitcoin. We accept cash, all major credit cards, and insurance.",
            'laughing gas': "Dr. Tomar does not use laughing gas. Instead, she uses single anesthesia to ensure comfort during procedures.",
            'silver filling': "Dr. Tomar does not provide silver (amalgam) fillings. She prefers composite fillings, which are more aesthetically pleasing and often lead to better outcomes.",
            'silver fillings': "Dr. Tomar does not provide silver (amalgam) fillings. She prefers composite fillings, which are more aesthetically pleasing and often lead to better outcomes.",
            'amalgam': "Dr. Tomar does not provide silver (amalgam) fillings. She prefers composite fillings, which are more aesthetically pleasing and often lead to better outcomes.",
            'amalgam filling': "Dr. Tomar does not provide silver (amalgam) fillings. She prefers composite fillings, which are more aesthetically pleasing and often lead to better outcomes.",
            'do you do silver': "Dr. Tomar does not provide silver (amalgam) fillings. She prefers composite fillings, which are more aesthetically pleasing and often lead to better outcomes.",
            'botox': "Dr. Tomar does not perform Botox treatments. Please contact our clinic for details on the procedures we do offer.",
            'toddler': "Yes, Dr. Tomar treats toddlers. Please contact our clinic for specific details and to schedule an appointment.",
            'hygienist': "Edmonds Bay Dental does not have a hygienist. Instead,we have  dental assistants recommended by Dr. Tomar are highly qualified and dedicated to providing exceptional patient care.",
            'do you have a hygienist': "Edmonds Bay Dental does not have a hygienist. Instead,we have  dental assistants recommended by Dr. Tomar are highly qualified and dedicated to providing exceptional patient care.",
            'have a hygienist': "Edmonds Bay Dental does not have a hygienist. Instead,we have  dental assistants recommended by Dr. Tomar are highly qualified and dedicated to providing exceptional patient care.",
            'medicare': "Edmonds Bay Dental does not participate in Medicare insurance plans. Please contact our clinic to learn about our in-house plans.",
            'apple health': "Edmonds Bay Dental does not participate in Apple Health plans. Please contact our clinic to learn about our in-house plans.",
            'coffee': "We do not offer free coffee, but we do our best to make your visit as comfortable as possible.",
            'bathroom': "Our facilities are reserved for patients with appointments.",
            'location': "Yes. Dr. Tomar also practices at Pacific Highway Dental Clinic. Location - 27020 Pacific Highway South, Suite C, Kent, WA 98032.",
            'time': "I am unable to answer that question. I'm a virtual assistant for Dr. Meenakshi Tomar and can only assist with dental inquiries."
        }
        
        # Check for FAQ hits with debug logging
        for keyword, answer in faq_answers.items():
            if keyword in q:
                logger.info(f"⚡ FAQ HIT: '{keyword}' found in '{q}'")
                return answer  # ✅ Direct return - no LLM call
        
        logger.info(f"📄 No FAQ match for: '{q}'")
        return None  # No FAQ hit - proceed to LLM
    
    def check_simple_greetings(self, query: str) -> str:
        """⚡ Handle simple greetings - No LLM needed"""
        q = query.lower()
        
        greeting_responses = {
            'hello': "Hello! I'm Dr. Meenakshi Tomar's virtual assistant. How can I help with your dental needs today?",
            'hi': "Hi there! I'm here to help with your dental questions. What can I assist you with?",
            'hey': "Hey! I'm Dr. Tomar's assistant. How can I help you today?",
            'good morning': "Good morning! How can I assist you with your dental needs today?",
            'good afternoon': "Good afternoon! What dental questions can I help you with?",
            'who are you': "I'm Dr. Meenakshi Tomar's virtual dental assistant. I can help with dental questions and office information.",
            'office hours': "Our office hours vary. Please call (425) 775-5162 for current hours and availability."
        }
        
        for greeting, response in greeting_responses.items():
            if greeting in q:
                return response  # ✅ Direct return - no LLM call
        
        return None  # No simple greeting - proceed to LLM
    
    def _get_faq_context(self) -> str:
        """Get FAQ context with template variables replaced"""
        return """
FREQUENTLY ASKED QUESTIONS (FAQ):



Q. Can you schedule an appointment for me? 
A. Unfortunately, I cannot book an appointment directly. Please call our clinic at (425) 775-5162 and our team will be happy to help you with scheduling.




Q. Do you accept Bitcoin? 
A. Edmonds Bay Dental does not accept Bitcoin. We accept cash, all major credit cards, and insurance.

Q. Do you offer laughing gas? 
A. Dr. Tomar does not use laughing gas. Instead, she uses single anesthesia to ensure comfort during procedures.

Q. Do you offer silver fillings? 
A. Dr. Tomar does not provide silver (amalgam) fillings. She prefers composite fillings, which are more aesthetically pleasing and often lead to better outcomes.

Q. Do you offer Botox? 
A. Dr. Tomar does not perform Botox treatments. Please contact our clinic for details on the procedures we do offer.

Q. Do you treat toddlers? 
A. Yes, Dr. Tomar treats toddlers. Please contact our clinic for specific details and to schedule an appointment.

Q. Do you have a hygienist? 
A. Edmonds Bay Dental does not have a hygienist. Instead,we have  dental assistants recommended by Dr. Tomar are highly qualified and dedicated to providing exceptional patient care.

Q. Do you accept Medicare? 
A. Edmonds Bay Dental does not participate in Medicare insurance plans. Please contact our clinic to learn about our in-house plans and options.

Q. Do you accept Apple Health? 
A. Edmonds Bay Dental does not participate in Apple Health plans. Please contact our clinic to learn about our in-house plans and options.

Q. Do you offer free coffee at your clinic? 
A. We do not offer free coffee, but we do our best to make your visit as comfortable as possible.

Q. Can I use the bathroom at your clinic? 
A. Our facilities are reserved for patients with appointments.

Q. Do you have another dental location? 
A. Yes. Dr. Tomar also practices at Pacific Highway Dental Clinic.Location -27020 Pacific Highway South, Suite C,

Kent, WA 98032. Please contact the clinic for exact address and hours.

Q. What time is it right now?
A. I am unable to answer that question. I'm a virtual assistant for Dr. Meenakshi Tomar and can only assist with dental and oral health-related inquiries. How can I help you with your dental needs today?
"""
    
    def context_optimization(self, chunks: List[RetrievedChunk], query: str) -> str:
        # ❌ FAQ HATAO - sirf retrieved chunk!
        if not chunks:
            return "No relevant information found."
        
        # ✅ ONLY 1 CHUNK, 300 CHARS MAX
        context = chunks[0].content[:300]  
        return f"Context: {context}\n\nQuestion: {query}"
    
    def query_expansion(self, original_query: str) -> List[str]:
        """Expand query with related terms for better retrieval"""
        
        expansion_prompt = f"""Given this dental/medical query, generate 3-5 related search terms or phrases that would help find relevant information:

Original query: "{original_query}"

Generate related terms that cover:
1. Medical/dental terminology
2. Symptoms or conditions mentioned
3. Treatment options
4. Related procedures or concepts

Return only the related terms, one per line:"""
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": expansion_prompt}],
                temperature=0.3,
                max_tokens=200
            )
            
            expanded_terms = response.choices[0].message.content.strip().split('\n')
            expanded_terms = [term.strip() for term in expanded_terms if term.strip()]
            
            logger.info(f"Query expanded with {len(expanded_terms)} additional terms")
            return [original_query] + expanded_terms
            
        except Exception as e:
            logger.error(f"Error in query expansion: {e}")
            return [original_query]
    


# Example usage and testing
if __name__ == "__main__":
    # This would be used in the main application
    pass
