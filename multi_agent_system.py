"""
Multi-Agent System for Specialized Dental Consultation
Implements different specialist agents for various dental domains

Classifier + RAG Pipeline:
model = "gpt-4o-mini"

Final Answer Agent:
model = "gpt-4o-mini"
"""

import os
import json
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import openai
from openai import AsyncOpenAI
from groq import AsyncGroq
from loguru import logger
import asyncio
from office_status_helper import check_office_status, get_dynamic_followup_question
from sentence_transformers import SentenceTransformer
import numpy as np
from routing_guard import RoutingGuard
from routing_metrics import RoutingMetrics

# AgentOps compatibility
try:
    import agentops
    AGENTOPS_AVAILABLE = True
except ImportError:
    logger.warning("AgentOps not available. Monitoring features disabled.")
    AGENTOPS_AVAILABLE = False

    # Create dummy decorator
    class DummyAgentOps:
        @staticmethod
        def record_function(name):
            def decorator(func):
                return func
            return decorator

        @staticmethod
        def init(*args, **kwargs):
            pass

        @staticmethod
        def record_action(*args, **kwargs):
            pass

    agentops = DummyAgentOps()



class AgentType(Enum):
    SCHEDULING = "scheduling"
    RAG = "rag"
    DIRECT_LLM = "direct_llm"

@dataclass
class AgentResponse:
    content: str
    confidence: float
    agent_type: AgentType
    reasoning_steps: List[str]
    quality_score: float
    attempts_used: int

class ParallelClassifier:
    """Parallel intent classification and language detection"""
    
    def __init__(self, groq_client):
        self.groq_client = groq_client
        
        # System prompts (static for caching)
        self.INTENT_SYSTEM_PROMPT = """
You are an intent classifier for a dental clinic.

Classify into ONE category ONLY:
- scheduling
- rag
- direct_llm

Reply with ONLY ONE WORD: "scheduling", "rag", or "direct_llm"

🔹 CLASSIFY AS "scheduling" if query involves TIME, AVAILABILITY, APPOINTMENTS, or EMERGENCY (ANY LANGUAGE) - MUST BE VERY SPECIFIC:
- Time references with appointment intent: "today appointment", "tomorrow appointment", "aaj appointment", "kal appointment"
- Availability with time: "open today", "close today", "hours today", "khule aaj", "band aaj"
- Direct appointment booking: "book appointment", "schedule appointment", "appointment chahiye", "appointment leni hai"
- Emergency with time: "emergency today", "urgent appointment", "emergency aaj", "turant appointment"
- Cancel/reschedule existing: "cancel appointment", "reschedule appointment", "appointment cancel", "appointment change"

IMPORTANT: If question is about SERVICES, POLICIES, or DOCTOR INFO (even with "can I see") → ALWAYS rag

🔹 CLASSIFY AS "rag" if answer depends on CLINIC/DOCTOR/POLICY/SERVICES (but NOT time-related):
- Dr Tomar specific info ("Does Dr Tomar do X?", "Can Dr Tomar perform Y?")
- Patient eligibility ("Can I see Dr Tomar if I live out of state?", "Do you accept patients from other states?")
- Costs/prices/fees
- Insurance accepted
- Clinic locations
- Equipment/laser/certifications
- Staff languages and qualifications
- Services offered at THIS clinic
- Staff information ("Do you have a hygienist?", "What staff do you have?")
- Clinic policies and procedures

🔹 CLASSIFY AS "direct_llm" ONLY for PURE EDUCATIONAL "WHAT" or "WHY" questions:
- Must start with "what" or "why"
- NO mention of clinic, doctor, or "you"
- Pure definitions: "what is tooth decay", "what is root canal"
- Pure explanations: "why do gums bleed", "why teeth hurt"
- Medical advice: "what medicine can i take", "what medication for toothache"

CRITICAL RULES:
- Time/availability/appointments → ONLY scheduling if CLEARLY about booking/timing
- Clinic services/staff/policies/doctor info → ALWAYS rag (even with "can I see", "do you accept")
- If NOT pure appointment booking → rag
- If asks about services/procedures/policies at clinic → ALWAYS rag
- "Can I see Dr X" questions about eligibility/policy → ALWAYS rag
- "Can I see Dr X today" questions about timing → scheduling

EXAMPLES:
"Book appointment today" → scheduling
"Are you open today?" → scheduling
"Appointment tomorrow" → scheduling
"Emergency appointment today" → scheduling
"Cancel my appointment" → scheduling
"Can you see me?" → scheduling
"Can you see me today?" → scheduling
"Can I see Dr Tomar if I live out of state?" → rag
"Do you accept patients from other states?" → rag
"Do you have a hygienist?" → rag
"Do you accept insurance?" → rag
"How much does root canal cost?" → rag
"Does Dr Tomar use laser?" → rag
"Can Dr Tomar perform root canal?" → rag
"Do you do implants?" → rag
"What is tooth decay?" → direct_llm
"Why do gums bleed?" → direct_llm
"What medicine can I take for toothache?" → direct_llm
"""
        
        self.LANGUAGE_SYSTEM_PROMPT = """
You are a language detection system.

Detect the PRIMARY language based on CONTEXT and MEANING.

Reply with ONE WORD ONLY from:
- English
- Hindi
- Spanish
- Punjabi

Rules:
- Analyze the WORDS and CONTEXT, not just script
- If Hindi/Punjabi words written in English script → detect as Hindi/Punjabi
- If text has Devanagari script (आ, इ, etc.) → Hindi
- If text has Gurmukhi script (ਅ, ਆ, etc.) → Punjabi
- If text has Spanish accents (á, é, í, ñ) → Spanish
- Use context clues from the words used

EXAMPLES:
"who is dr tomar" → English
"daant m drd ku hota hai" → Hindi (Hindi words in English script)
"aaj office khula hai" → Hindi (Hindi words in English script)
"आज ऑफिस खुला है" → Hindi (Devanagari script)
"ਅੱਜ ਖੁੱਲਾ ਹੈ" → Punjabi (Gurmukhi script)
"¿Están abiertos?" → Spanish (Spanish punctuation)
"kya aap root canal karte hain" → Hindi (Hindi words)
"""
    
    async def classify_parallel(self, query: str) -> tuple[AgentType, str]:
        """Single call using both prompts combined"""
        try:
            # Remove script-based detection - let LLM decide based on context
            detected_language = None  # Always let LLM decide based on context
            
            # Combine both system prompts into one
            combined_prompt = f"{self.INTENT_SYSTEM_PROMPT}\n\n{self.LANGUAGE_SYSTEM_PROMPT}\n\nFor the query below, provide both classifications in this format:\nINTENT: [scheduling/general]\nLANGUAGE: [English/Hindi/Spanish/Punjabi]"
            
            response = await self.groq_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": combined_prompt},
                    {"role": "user", "content": f"Query: {query}"}
                ],
                temperature=0.0,
                max_tokens=30
            )
            
            content = response.choices[0].message.content.strip()
            
            # Parse response
            intent = AgentType.RAG  # Default to RAG (safer)
            language = "English"  # Default language
            
            for line in content.split('\n'):
                if line.startswith('INTENT:'):
                    intent_str = line.split(':', 1)[1].strip().lower()
                    if 'scheduling' in intent_str:
                        intent = AgentType.SCHEDULING
                    elif 'rag' in intent_str:
                        intent = AgentType.RAG
                    else:
                        intent = AgentType.DIRECT_LLM
                elif line.startswith('LANGUAGE:'):
                    language = line.split(':', 1)[1].strip()
            
            logger.debug(f"Language detection: Script={detected_language}, Final={language}")
            return intent, language
            
        except Exception as e:
            logger.warning(f"Combined classification failed: {e}")
            return AgentType.DIRECT_LLM, "English"


class RAGAgent:
    """RAG agent for clinic-specific queries"""
    
    def __init__(self, openai_client, groq_client):
        self.client = openai_client
        self.groq_client = groq_client
        self.agent_type = AgentType.RAG
        
        # Advanced prompts for RAG queries
        from advanced_prompts import GeneralAgentPrompts
        self.advanced_prompts = GeneralAgentPrompts()
        self._system_prompt = self.advanced_prompts.get_system_prompt()
    
    async def process_query(
        self, 
        user_question: str, 
        context: str,
        detected_lang: str = "English",
        stream: bool = False
    ):
        """Process RAG queries with context"""
        try:
            user_prompt = self.advanced_prompts.get_user_prompt(
                user_question, context, "", detected_lang
            )
            
            response = await self.groq_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": self._system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0,
                max_tokens=400,
                stream=stream
            )
            
            if stream:
                return response
            
            return AgentResponse(
                content=response.choices[0].message.content.strip(),
                confidence=0.85,
                agent_type=self.agent_type,
                reasoning_steps=["RAG + LLM"],
                quality_score=85.0,
                attempts_used=1
            )
        except Exception as e:
            logger.error(f"RAGAgent error: {e}")
            if stream:
                async def error_stream():
                    yield "I'm having difficulty processing your question. Please try again."
                return error_stream()
            return AgentResponse(
                content="I'm having difficulty processing your question. Please try again.",
                confidence=0.0,
                agent_type=self.agent_type,
                reasoning_steps=[],
                quality_score=0.0,
                attempts_used=1
            )

class DirectLLMAgent:
    """Direct LLM agent for general dental knowledge"""
    
    def __init__(self, groq_client):
        self.groq_client = groq_client
        self.agent_type = AgentType.DIRECT_LLM
        
        self._system_prompt = """
You are a virtual assistant of Dr. Meenakshi Tomar providing general dental knowledge.

Provide clear, accurate information about:
- Dental definitions and terminology
- Common symptoms and their general causes
- General treatment approaches (not clinic-specific)

DO NOT provide:
- Specific pricing or costs
- Clinic-specific information
- Appointment scheduling
- Medical diagnosis

ABSOLUTE RESTRICTIONS:
- NEVER mention clinic hours, office days, or availability
- NEVER suggest calling to book or schedule an appointment
- NEVER mention phone number or clinic address

Keep responses concise (2-3 sentences) and educational.
"""
    
    async def process_query(
        self, 
        user_question: str,
        detected_lang: str = "English",
        stream: bool = False
    ):
        """Process direct LLM queries (no RAG)"""
        try:
            response = await self.groq_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": self._system_prompt},
                    {"role": "user", "content": f"Question: {user_question}\n\nAnswer in {detected_lang}:"}
                ],
                temperature=0.3,
                max_tokens=300,
                stream=stream
            )
            
            if stream:
                return response
            
            return AgentResponse(
                content=response.choices[0].message.content.strip(),
                confidence=0.75,
                agent_type=self.agent_type,
                reasoning_steps=["Direct LLM"],
                quality_score=75.0,
                attempts_used=1
            )
        except Exception as e:
            logger.error(f"DirectLLMAgent error: {e}")
            if stream:
                async def error_stream():
                    yield "I'm having difficulty processing your question. Please try again."
                return error_stream()
            return AgentResponse(
                content="I'm having difficulty processing your question. Please try again.",
                confidence=0.0,
                agent_type=self.agent_type,
                reasoning_steps=[],
                quality_score=0.0,
                attempts_used=1
            )

class SchedulingAgent:
    """Scheduling agent with custom logic"""
    
    def __init__(self, openai_client):
        self.client = openai_client
        self.agent_type = AgentType.SCHEDULING
        self.groq_client = AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))
        # Only use Groq client for SchedulingAgent
    
    def get_current_time_info(self) -> Dict[str, any]:
        """Get current time info"""
        from datetime import datetime, timedelta
        import pytz
        
        pacific_tz = pytz.timezone('America/Los_Angeles')
        now = datetime.now(pacific_tz)
        tomorrow = now + timedelta(days=1)
        
        return {
            'current_day': now.strftime('%A'),
            'tomorrow_day': tomorrow.strftime('%A'),
            'hour': now.hour,
            'time_str': now.strftime('%I:%M %p')
        }
    
    def get_next_open_day(self, current_day: str) -> str:
        """Get next open day"""
        days = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday']
        open_days = {'Monday', 'Tuesday', 'Thursday'}
        
        idx = days.index(current_day)
        for i in range(1, 8):
            next_day = days[(idx + i) % 7]
            if next_day in open_days:
                return next_day
        return 'Tuesday'
    
    def detect_scheduling_intent(self, user_question: str) -> str:
        """Fast intent detection for scheduling queries with multilingual support"""
        q = user_question.lower()
        
        # Same day requests (today)
        if any(word in q for word in ['today', 'same day', 'aaj', 'आज','आज ही','hoy','el mismo día','hoy mismo','el día de hoy','ਅੱਜ','ਅੱਜ ਹੀ','ਉਸੇ ਦਿਨ']):
            return 'same_day_request'
        
        # Tomorrow requests
        elif any(word in q for word in ['tomorrow', 'next',"kl","kal","khule ho","open ho",'कल','कल के लिए','mañana','el día de mañana','ਕੱਲ੍ਹ','ਕਲ','siguiente','próxima vez','ਗਲਾ']):
            return 'tomorrow_request'
        
        # "Can you see me" requests - PUNJABI KEYWORDS ADDED
        elif any(phrase in q for phrase in [
            'can you see me', 'see me','mil sakta hai','mujhe mil sakta hai',
            'क्या आप मुझे देख सकते हैं','क्या आप मुझे आज देख सकते हैं',
            'puede verme?','¿me puede ver?','¿pueden verme hoy?',
            'ਕੀ ਤੁਸੀਂ ਮੈਨੂੰ ਦੇਖ ਸਕਦੇ ਹੋ','ਕੀ ਤੁਸੀਂ ਮੈਨੂੰ ਅੱਜ ਦੇਖ ਸਕਦੇ ਹੋ',
            'ajj mainu dekh sakde ho','tussi meri appointment laga sakde ho',
            'ਤੁਸੀਂ ਮੇਰੀ ਅਪੋਇੰਟਮੈਂਟ ਲਗਾ ਸਕਦੇ ਹੋ','appointment laga sakde ho'
        ]):
            return 'see_me_request'
        
        # Weekend inquiries
        elif any(phrase in q for phrase in ['fin de semana','weekend', 'saturday', 'sunday', 'weekends','वीकेंड','शनिवार','रविवार','weekend pe','weekend par','sábado','domingo','ਹਫ਼ਤੇ ਦੇ ਅੰਤ','ਸ਼ਨੀਵਾਰ','ਐਤਵਾਰ']):
            return 'weekend_inquiry'
        
        # Office hours inquiries
        elif any(word in q for word in ['ਬੰਦ','abierto','cerrado','hours', 'open', 'close', 'khule', 'band','समय','टाइमिंग','खुलने का समय','बंद होने का समय','horario','hora de apertura','hora de cierre','ਖੁਲ੍ਹਣ ਦਾ ਸਮਾਂ','ਬੰਦ ਹੋਣ ਦਾ ਸਮਾਂ']):
            return 'hours_inquiry'
        
        # Cancel/reschedule requests
        elif any(word in q for word in ['cancel', 'reschedule','modified', 'change','रद्द','कैंसिल','दोबारा बुक','बदलना','बदल दीजिए','cambiar','reprogramar','modificar','ਰੱਦ ਕਰੋ','ਮੁੜ-ਤੈਅ ਕਰਨਾ','ਬਦਲਣਾ']):
            return 'modify_appointment'
        
        # Emergency requests
        elif any(word in q for word in ['emergency scheduling','urgent','immediate', 'emergency','आपातकालीन','तत्काल','urgente','inmediato','ਤੁਰੰਤ','ਐਮਰਜੈਂਸੀ','ਫੌਰੀ','emergencia','ਤੁਰੰਤ ਸਹਾਇਤਾ','cita de emergencia']):
            return "emergency_request"
        
        # General appointment booking - PUNJABI KEYWORDS ADDED
        elif any(phrase in q for phrase in [
            'mil sakti hai', 'le sakta hun', 'book kar sakte hain', 'appointment',
            'ਅਪੋਇੰਟਮੈਂਟ','ਮਿਲ ਸਕਦੀ ਹੈ','ਲਗਾ ਸਕਦੇ ਹੋ','ਬੁੱਕ ਕਰ ਸਕਦੇ ਹਾਂ',
            'appointment laga', 'book karna', 'मिल सकती है', 'बुक कर सकते हैं'
        ]):
            return 'schedule_request'
        else:
            return 'schedule_request'
    
    def generate_response(self, intent: str, time_info: Dict) -> str:
        """Generate responses with proper office hours logic"""
        logger.info(f"📋 Scheduling: generate_response called | Intent: {intent} | Day: {time_info['current_day']}")
        current_day = time_info['current_day']
        tomorrow_day = time_info.get('tomorrow_day', '')
        hour = time_info['hour']
        next_open = self.get_next_open_day(current_day)
        
        # Check office status
        is_open_day = current_day in ['Monday', 'Tuesday', 'Thursday']
        is_office_hours = 7 <= hour < 18
        is_open = is_open_day and is_office_hours
        
        # Check tomorrow status
        is_tomorrow_open = tomorrow_day in ['Monday', 'Tuesday', 'Thursday']
        
        if intent == 'same_day_request':
            if not is_open_day:
                return (f"Unfortunately,Our office is closed today ({current_day}). "
            f"The next available day is {next_open}, from 7 AM to 6 PM.\n\n"
             f"I'm unable to schedule appointments directly, but our scheduling team can assist you with same-day availability.\n\n" 
           
            f"📞 Please call us at (425) 775-5162 to schedule your appointment.")
                
            elif is_open:
                return (
            "Dr. Tomar's Clinic is open today until 6 PM. "
            "I'm unable to schedule appointments directly, but our scheduling team can assist you with same-day availability.\n\n"
            "📞 Please call us at (425) 775-5162 to schedule your appointment."
)
            elif hour < 7:
                return (
            "Unfortunately,Our clinic is currently closed but will open today at 7 AM. "
            "Same-day appointments are available once we open. "
            "I'm unable to schedule appointments directly, but our scheduling team can assist.\n\n"
            "📞 Please call us at (425) 775-5162 to book your appointment.")  
            else:  # hour >= 18
                return (
            f"Unfortunately,Our office has closed for the day (after 6 PM). "
            f"The next available day is {next_open}, from 7 AM to 6 PM.\n\n"
            "📞 Please call us at (425) 775-5162 to schedule your appointment."
        )
  
        elif intent == 'see_me_request':

            if not is_open_day:
             return (
            f"Unfortunately,Dr. Tomar's office is closed today ({current_day}). "
            f"The next available day is {next_open}, from 7 AM to 6 PM.\n\n"
            "**Open Office Hours:**\n"
            "• Monday: 7 AM - 6 PM\n"
            "• Tuesday: 7 AM - 6 PM\n"
            "• Thursday: 7 AM - 6 PM\n\n"
            
            "📞 Please call us at (425) 775-5162 for appointments."
        )

            elif is_open:
              return (
            "Dr. Tomar's Clinic is open today until 6 PM.\n\n"
            "**Office Hours:**\n"
            "• Monday: 7 AM - 6 PM\n"
            "• Tuesday: 7 AM - 6 PM\n"
            "• Thursday: 7 AM - 6 PM\n"
            "• Wednesday, Friday, Weekend: Closed\n\n"
            "📞 Please call us at (425) 775-5162 to schedule your visit."
        )

            elif hour < 7:
             return (
            "Unfortunately,Our office is currently closed but will open today at 7 AM. "
            "You can call to check availability once we open.\n\n"
            "**Office Hours:**\n"
            "• Monday: 7 AM - 6 PM\n"
            "• Tuesday: 7 AM - 6 PM\n"
            "• Thursday: 7 AM - 6 PM\n\n"
            
            "📞 Please call us at (425) 775-5162 for appointments."
        )

            else:  # hour >= 18
              return (
            f"Our office has closed for the day (after 6 PM). "
            f"The next available day is {next_open}, from 7 AM to 6 PM.\n\n"
            "**Office Hours:**\n"
            "• Monday: 7 AM - 6 PM\n"
            "• Tuesday: 7 AM - 6 PM\n"
            "• Thursday: 7 AM - 6 PM\n"
            "• Wednesday, Friday, Weekend: Closed\n\n"
            "📞 Please call us at (425) 775-5162 for appointments."
        )

        elif intent == 'hours_inquiry':
        
          if not is_open_day:
           return (
            f"Unfortunately,Our office is closed today ({current_day}). "
            f"We will reopen on {next_open} from 7 AM to 6 PM.\n\n"
            "**Office Hours:** Monday, Tuesday, Thursday – 7 AM to 6 PM.\n\n"
           
            "📞 For more details, please call (425) 775-5162."
        )

          elif is_open:
           return (
            "We're currently open until 6 PM today.\n\n"
            "**Regular Hours:** Monday, Tuesday, Thursday – 7 AM to 6 PM.\n"
            "Closed on Wednesday, Friday, and weekends.\n\n"
            "📞 Please call (425) 775-5162 to schedule your appointment."
        )

          elif hour < 7:
           return (
            "We're currently closed but will open today at 7 AM.\n\n"
            "**Regular Hours:** Monday, Tuesday, Thursday – 7 AM to 6 PM.\n\n"
            
            "📞 Please call (425) 775-5162 for scheduling assistance."
        )

          else:  # hour >= 18
           return (
            f"Unfortunately,Our office has closed for the day (after 6 PM). "
            f"We'll reopen on {next_open} from 7 AM to 6 PM.\n\n"
            "📞 For any scheduling needs, please call (425) 775-5162." )

        elif intent == 'modify_appointment':
          if not is_open_day:
           return (
            f"Unfortunately,Our office is closed today ({current_day}). "
            f"To reschedule or cancel your appointment, please call (425) 775-5162. "
            f"We will reopen on {next_open} from 7 AM to 6 PM."
        )

          elif is_open:
           return (
            "Our clinic is open today until 6 PM. "
            "To reschedule or cancel your appointment, please call (425) 775-5162."
        )

          elif hour < 7:
           return (
            "Unfortunately,We're currently closed but will open today at 7 AM. "
            "You can call us at (425) 775-5162 to cancel or reschedule your appointment once we open."
        )

          else:  # hour >= 18
           return (
            f"Unfortunately,Our office has closed for the day (after 6 PM). "
            f"To reschedule or cancel, please call (425) 775-5162. "
            f"We'll reopen on {next_open} from 7 AM to 6 PM."
        )
       
        elif intent == 'emergency_request':
          if not is_open_day:
            return (
            f"🚨 For dental emergencies, our office is closed today ({current_day}).\n\n"
            f"The next available day is {next_open}, from 7 AM to 6 PM.\n\n"
            "If you are experiencing severe pain, swelling, or bleeding, "
            "please contact us as soon as we open.\n\n"
            "📞 Emergency assistance: (425) 775-5162"
        )

          elif is_open:
            return (
            "🚨 Dental emergency care is available right now.\n\n"
            "Our clinic is currently open until 6 PM.\n"
            "I’m unable to schedule appointments directly, but our team can help you immediately.\n\n"
            "📞 Call now for emergency care: (425) 775-5162"
        )

          elif hour < 7:
            return (
            "🚨 Our clinic is currently closed but will open today at 7 AM.\n\n"
            "If you are experiencing severe pain, swelling, or bleeding, "
            "please call us as soon as we open for emergency care.\n\n"
            "📞 Emergency line: (425) 775-5162"
        )

          elif hour >= 18:
            return (
            "🚨 Our office has closed for the day (after 6 PM).\n\n"
            f"For dental emergencies, please contact us first thing on {next_open} "
            "from 7 AM to 6 PM.\n\n"
            "📞 Emergency assistance: (425) 775-5162"
        )
        

        elif intent == 'weekend_inquiry':
         return (
        "Unfortunately, Dr. Tomar's office is closed on weekends (Saturday and Sunday). "
        "We're open Monday, Tuesday, and Thursday from 7 AM to 6 PM.\n\n"
        "📞 Please call (425) 775-5162 to schedule your appointment during our open days."
    )

        elif intent == 'tomorrow_request':
            if is_tomorrow_open:
                return (
                    f"Our office will be open tomorrow ({tomorrow_day}) from 7 AM to 6 PM. "
                    "📞 Please call (425) 775-5162 to schedule your appointment."
                )
            else:
                next_after_tomorrow = self.get_next_open_day(tomorrow_day)
                return (
                    f"Our office will be closed tomorrow ({tomorrow_day}). "
                    f"The next available day is {next_after_tomorrow}, from 7 AM to 6 PM.\n\n"
                    "📞 Please call (425) 775-5162 to schedule your appointment."
                )

        else:  # schedule_request
            if not is_open_day:
                return (
                    f"Unfortunately,Our office is closed today ({current_day}). "
                    f"We'll reopen on {next_open} from 7 AM to 6 PM. "
                    "I'm unable to schedule appointments directly, but our scheduling team can assist you.\n\n"
                    "📞 Please call (425) 775-5162 to book your appointment."
                )
            elif is_open:
                return (
                    "Our clinic is open right now until 6 PM. "
                    "I'm unable to schedule appointments directly, but our team will gladly help you find the next available slot.\n\n"
                    "📞 Please call (425) 775-5162 to schedule your appointment."
                )
            elif hour < 7:
                return (
                    "Unfortunately,We're currently closed but will open today at 7 AM. "
                    "Our team will be happy to assist with booking once we open.\n\n"
                    "📞 Please call (425) 775-5162 to schedule your appointment."
                )
            else:  # hour >= 18
                return (
                    f"Our office has closed for the day (after 6 PM). "
                    f"The next available day is {next_open}, from 7 AM to 6 PM.\n\n"
                    "📞 Please call (425) 775-5162 to schedule your appointment."
                )

    async def process_query(
        self, 
        user_question: str, 
        context: str = "",
        conversation_history: str = "",
        detected_lang: str = "English"
    ) -> AgentResponse:
        """Process scheduling queries"""
        return await self.process_scheduling_query_async(user_question, context, detected_lang)
    
    async def process_scheduling_query_async(
        self, 
        user_question: str, 
        context: str = "", 
        detected_lang: str = "English"
    ) -> AgentResponse:
        """Simple scheduling with language translation"""
        
        # Get time info and detect intent
        time_info = self.get_current_time_info()
        intent = self.detect_scheduling_intent(user_question)
        
        # Generate base response in English
        english_response = self.generate_response(intent, time_info)
        
        # If English, return as is
        if detected_lang == "English":
            return AgentResponse(
                content=english_response,
                confidence=0.95,
                agent_type=AgentType.SCHEDULING,
                reasoning_steps=[f"Intent: {intent}"],
                quality_score=95.0,
                attempts_used=1
            )
        
        # Translate to detected language
        try:
            # Log translation attempt
            logger.info(f"🌍 Translating to: {detected_lang}")
            
            translated_response = await self.groq_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": f"You are a professional translator. Translate ONLY to {detected_lang}.\n\nCRITICAL RULES:\n- Keep phone numbers EXACTLY: (425) 775-5162\n- Keep ALL day names in English: Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday\n- Keep temporal words in English: today, tomorrow, weekend\n- Keep times in English: 7 AM, 6 PM\n- Keep emojis: 📞, 🚨\n\nEXAMPLES:\nEnglish → Hindi: 'Our office will be closed tomorrow (Wednesday).' → 'हमारा कार्यालय tomorrow (Wednesday) बंद रहेगा।'\nEnglish → Punjabi: 'Our office will be closed tomorrow (Wednesday).' → 'ਸਾਡਾ ਦਫ਼ਤਰ tomorrow (Wednesday) ਬੰਦ ਰਹੇਗਾ।'\nEnglish → Spanish: 'Our office will be closed tomorrow (Wednesday).' → 'Nuestra oficina estará cerrada tomorrow (Wednesday).'\n\nTranslate ONLY to {detected_lang}. Do NOT add notes."},
                    {"role": "user", "content": f"Translate to {detected_lang}:\n\n{english_response}"}
                ],
                temperature=0,
                max_tokens=300
            )
            
            final_content = translated_response.choices[0].message.content.strip()
            logger.info(f"✅ Translation complete: {final_content[:50]}...")
            
        except Exception as e:
            logger.error(f"Translation failed: {e}")
            final_content = english_response  # Fallback to English
        
        return AgentResponse(
            content=final_content,
            confidence=0.95,
            agent_type=AgentType.SCHEDULING,
            reasoning_steps=[f"Intent: {intent}", f"Language: {detected_lang}"],
            quality_score=95.0,
            attempts_used=1
        )



class MultiAgentOrchestrator:
    """Orchestrates routing with guard and metrics"""
    
    def __init__(self, openai_client):
        self.guard = RoutingGuard()
        self.metrics = RoutingMetrics()
        
        self.groq_client = AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))
        
        self.scheduling_agent = SchedulingAgent(openai_client)
        self.rag_agent = RAGAgent(openai_client, self.groq_client)
        self.direct_agent = DirectLLMAgent(self.groq_client)
        
        self.classifier = ParallelClassifier(self.groq_client)
    
    async def process_consultation(
        self,
        user_question: str,
        conversation_context: str = "",
        stream: bool = False
    ):
        # ---------- LAYER 0: GUARD ----------
        guard_flag = self.guard.looks_like_scheduling(user_question)
        
        # ---------- LAYER 1: LLM CLASSIFIER ----------
        llm_intent, detected_lang = await self.classifier.classify_parallel(
            user_question
        )
        
        final_intent = llm_intent
        
        # ---------- SAFETY OVERRIDE ----------
        if guard_flag and llm_intent == AgentType.DIRECT_LLM:
            final_intent = AgentType.SCHEDULING
        
        # ---------- EXECUTION ----------
        if final_intent == AgentType.SCHEDULING:
            response = await self.scheduling_agent.process_query(
                user_question,
                conversation_context,
                "",
                detected_lang
            )
            agent_used = "SchedulingAgent"
        
        elif final_intent == AgentType.RAG:
            response = await self.rag_agent.process_query(
                user_question,
                conversation_context,
                detected_lang,
                stream=stream
            )
            agent_used = "RAGAgent"
        
        else:
            response = await self.direct_agent.process_query(
                user_question,
                detected_lang,
                stream=stream
            )
            agent_used = "DirectLLMAgent"
        
        # ---------- METRICS ----------
        self.metrics.log(
            query=user_question,
            guard_triggered=guard_flag,
            llm_intent=llm_intent.value,
            final_intent=final_intent.value,
            agent_used=agent_used
        )
        
        return response
    
    async def process_parallel(self, user_question: str, context: str = "", conversation_history: str = "", stream: bool = False):
        """Process query - direct call to process_consultation"""
        return await self.process_consultation(user_question, conversation_history, stream)

# Example usage
if __name__ == "__main__":
    # This would be integrated into the main application
    pass