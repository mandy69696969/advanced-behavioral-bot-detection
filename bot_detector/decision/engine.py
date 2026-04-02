import time

class DecisionEngine:
    def __init__(self, thresholds: dict = None):
        self.thresholds = thresholds or {
            'block': 0.85,
            'challenge_puzzle': 0.75,
            'challenge_otp': 0.65,
            'challenge_invisible': 0.55,
            'flag': 0.40
        }
        self.history = []
        self.stats = {'block': 0, 'challenge': 0, 'flag': 0, 'pass': 0}

    def decide(self, score: float, session_id: str) -> dict:
        """
        Adaptive Authentication Decision Logic using dynamic thresholds.
        """
        action = "pass"
        challenge_type = None
        rationale = f"Score {score:.4f} is within normal bounds."

        t = self.thresholds
        if score >= t.get('block', 0.85):
            action = "block"
            rationale = "Critical bot probability detected."
        elif score >= t.get('challenge_puzzle', 0.75):
            action = "challenge"
            challenge_type = "puzzle"
            rationale = "High risk behavioral patterns. Mouse puzzle required."
        elif score >= t.get('challenge_otp', 0.65):
            action = "challenge"
            challenge_type = "otp"
            rationale = "Suspicious behavior. Multi-factor verification required."
        elif score >= t.get('challenge_invisible', 0.55):
            action = "challenge"
            challenge_type = "invisible_token"
            rationale = "Elevated risk. Background validation token issued."
        elif score >= t.get('flag', 0.40):
            action = "flag"
            rationale = "Behavioral anomalies detected. Session logged for review."

        self.stats[action] += 1
        self.history.append({
            "session_id": session_id,
            "score": score,
            "action": action,
            "challenge_type": challenge_type,
            "timestamp": time.time()
        })
        
        return {
            "action": action,
            "challenge_type": challenge_type,
            "rationale": rationale
        }

    def get_stats(self) -> dict:
        return self.stats
