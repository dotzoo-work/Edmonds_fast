# routing_metrics.py
from datetime import datetime

class RoutingMetrics:
    def log(
        self,
        query: str,
        guard_triggered: bool,
        llm_intent: str,
        final_intent: str,
        agent_used: str
    ):
        record = {
            "query": query,
            "guard_triggered": guard_triggered,
            "llm_intent": llm_intent,
            "final_intent": final_intent,
            "agent_used": agent_used,
            "timestamp": datetime.utcnow().isoformat(),
            "forced_override": guard_triggered and llm_intent != "scheduling" and final_intent == "scheduling"
        }

        # abhi simple logging
        print("ROUTING_METRIC:", record)

        # later → Mongo / ClickHouse / BigQuery
    
    @staticmethod
    def calculate_false_override_rate(logs: list) -> float:
        """Calculate false override rate from logs
        
        false_override_rate = forced_scheduling_but_not_scheduling / total_guard_triggered
        Target: < 5%
        """
        guard_triggered_count = sum(1 for log in logs if log.get("guard_triggered", False))
        forced_override_count = sum(1 for log in logs if log.get("forced_override", False))
        
        if guard_triggered_count == 0:
            return 0.0
        
        return (forced_override_count / guard_triggered_count) * 100