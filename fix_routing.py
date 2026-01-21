# Replace MultiAgentOrchestrator.process_parallel method
async def process_parallel_fixed(self, user_question: str, context: str = "", conversation_history: str = "") -> AgentResponse:
    """Process query - redirects to MultiAgentSystem.process_consultation_async"""
    logger.info(f"🔄 MultiAgentOrchestrator redirecting to MultiAgentSystem.process_consultation_async")
    
    # Create MultiAgentSystem instance and call process_consultation_async
    multi_agent_system = MultiAgentSystem(self.client)
    return await multi_agent_system.process_consultation_async(user_question, conversation_history)

# Monkey patch the method
MultiAgentOrchestrator.process_parallel = process_parallel_fixed