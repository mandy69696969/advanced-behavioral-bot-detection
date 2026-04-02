class AgentClassifier:
    def __init__(self):
        pass

    def classify(self, features: dict, score: float) -> str:
        """
        Classify the agent based on features and ML score.
        """
        # Feature-based heuristics
        if features.get('vel_std', 0) < 0.1 and features.get('dt_std', 0) < 0.1:
            return "naive_bot"
            
        if score > 0.9:
            # Check for high precision/rhythm
            if features.get('vel_skew', 0) < 0.5:
                return "advanced_bot"
            return "bot"
            
        if score > 0.7:
            return "suspicious_agent"
            
        if score < 0.3:
            return "human"
            
        return "unknown"

    def get_risk_level(self, agent_type: str) -> str:
        mapping = {
            "human": "low",
            "unknown": "medium",
            "suspicious_agent": "high",
            "bot": "critical",
            "naive_bot": "critical",
            "advanced_bot": "critical"
        }
        return mapping.get(agent_type, "medium")
