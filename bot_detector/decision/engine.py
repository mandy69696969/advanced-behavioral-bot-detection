class DecisionEngine:
    def __init__(self, thresholds: dict = None):
        self.thresholds = thresholds or {
            'block': 0.90,
            'challenge': 0.65,
            'flag': 0.40
        }
        self.stats = {'block': 0, 'challenge': 0, 'flag': 0, 'pass': 0}

    def decide(self, score: float, session_id: str = '') -> dict:
        if score >= self.thresholds['block']:
            action = 'block'
            challenge_type = None
            rationale = "High confidence bot patterns detected."
        elif score >= self.thresholds['challenge']:
            action = 'challenge'
            # Select challenge type based on sub-score
            if score >= 0.85:
                challenge_type = 'hard_captcha'
            elif score >= 0.75:
                challenge_type = 'puzzle'
            else:
                challenge_type = 'invisible_token'
            rationale = "Suspicious behavior; challenge required."
        elif score >= self.thresholds['flag']:
            action = 'flag'
            challenge_type = None
            rationale = "Behavioral anomalies detected; flagged for review."
        else:
            action = 'pass'
            challenge_type = None
            rationale = "Behavior consistent with human patterns."

        self.stats[action] += 1
        
        return {
            'action': action,
            'challenge_type': challenge_type,
            'score': float(score),
            'threshold_used': float(self.thresholds.get(action, 0.0)),
            'rationale': rationale
        }

    def update_thresholds(self, new_thresholds: dict):
        self.thresholds.update(new_thresholds)

    def get_stats(self) -> dict:
        return self.stats

    def reset_stats(self):
        self.stats = {k: 0 for k in self.stats}
