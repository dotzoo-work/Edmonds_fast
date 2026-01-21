# routing_guard.py
from typing import List
import numpy as np
from embedding_model import EMBED_MODEL

class RoutingGuard:
    def __init__(self):
        # TIME-BOUND scheduling intents ONLY (no clinic/doctor/services)
        self.scheduling_prototypes = [
            "can you see me today",
            "appointment today",
            "appointment tomorrow",
            "are you open today",
            "what time do you open",
            "emergency dental appointment today",
            "same day dental appointment"
        ]

        self.prototype_embeddings = [
            EMBED_MODEL.encode(p, normalize_embeddings=True)
            for p in self.scheduling_prototypes
        ]
        
        # Education patterns - guard must NOT trigger for these
        self.EDUCATION_PATTERNS = [
            "what is",
            "what are",
            "why",
            "define",
            "meaning of",
            "medicine",
            "medication",
            "what medicine",
            "what medication",
            "tooth decay",
            "dental implants",
            "toothache",
            "tooth pain"
        ]
        
        # Hard negative terms - guard must NOT trigger for these
        self.NEGATIVE_RAG_TERMS = [
            "address",
            "location",
            "insurance",
            "medicaid",
            "healthcare",
            "bitcoin",
            "staff",
            "hygienist",
            "languages",
            "spanish",
            "another location",
            "practice",
            "do you accept",
            "do you offer",
            "where",
            "who is",
            "about",
            "information",
            "qualification",
            "experience",
            "clinic ka address",
            "clinic address",
            "dr tomar kaun",
            "out of state",
            "other state",
            "live in",
            "patient from",
            "accept patients",
            "policy",
            "eligibility"
        ]
    
    def looks_like_scheduling(self, query: str) -> bool:
        q = query.lower()
        
        # 0️⃣ EDUCATION HARD NEGATIVE (TOP PRIORITY)
        if any(p in q for p in self.EDUCATION_PATTERNS):
            return False
        
        # 1️⃣ HARD NEGATIVE BLOCK
        if any(term in q for term in self.NEGATIVE_RAG_TERMS):
            return False
        
        # 2️⃣ TIME SIGNAL GATE - NO time = NO scheduling guard
        TIME_WORDS = [
            "today", "tomorrow", "aaj", "kal",
            "open", "close", "hours",
            "appointment",
            "emergency", "urgent"
        ]
        
        has_time_signal = any(w in q for w in TIME_WORDS)
        
        if not has_time_signal:
            return False
        
        # 3️⃣ EMBEDDING GUARD (LAST RESORT, HIGH THRESHOLD)
        return self.embedding_guard(query, threshold=0.85)

    def embedding_guard(self, query: str, threshold: float = 0.85) -> bool:
        q_emb = EMBED_MODEL.encode(query, normalize_embeddings=True)
        scores = [
            float(np.dot(q_emb, p_emb))
            for p_emb in self.prototype_embeddings
        ]
        return max(scores) >= threshold