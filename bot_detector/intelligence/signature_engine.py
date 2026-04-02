import numpy as np

class SignatureEngine:
    def __init__(self):
        self.signatures = {} # session_id -> signature

    def generate_signature(self, events: list) -> dict:
        """
        Extract behavioral signature from events.
        """
        if not events: return {}
        
        # Calculate velocities
        vels = []
        for i in range(1, len(events)):
            dt = events[i]['t'] - events[i-1]['t']
            if dt <= 0: continue
            dx = events[i]['x'] - events[i-1]['x']
            dy = events[i]['y'] - events[i-1]['y']
            dist = np.sqrt(dx**2 + dy**2)
            vels.append(dist / dt)
            
        if not vels: return {}
        
        return {
            "mean_vel": float(np.mean(vels)),
            "std_vel": float(np.std(vels)),
            "p90_vel": float(np.percentile(vels, 90)),
            "event_count": len(events)
        }

    def correlate(self, sig1: dict, sig2: dict) -> float:
        """
        Compare two signatures for similarity (0 to 1).
        """
        if not sig1 or not sig2: return 0.0
        
        # Simple Euclidean distance normalized
        d1 = abs(sig1.get('mean_vel', 0) - sig2.get('mean_vel', 0))
        d2 = abs(sig1.get('std_vel', 0) - sig2.get('std_vel', 0))
        
        # Heuristic similarity
        sim = 1.0 / (1.0 + d1 + d2)
        return float(sim)
