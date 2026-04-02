import json
import os
import time
from typing import Dict, List, Optional
from datetime import datetime

class AnalyticsEngine:
    def __init__(self, storage_path: str = "bot_detector/data/analytics.json"):
        self.storage_path = storage_path
        self.sessions = []
        self._load()

    def _load(self):
        if os.path.exists(self.storage_path):
            try:
                with open(self.storage_path, 'r') as f:
                    self.sessions = json.load(f)
            except Exception as e:
                print(f"Error loading analytics: {e}")

    def _save(self):
        try:
            os.makedirs(os.path.dirname(self.storage_path), exist_ok=True)
            # Keep only last 10,000 sessions for performance
            if len(self.sessions) > 10000:
                self.sessions = self.sessions[-10000:]
            with open(self.storage_path, 'w') as f:
                json.dump(self.sessions, f, indent=2)
        except Exception as e:
            print(f"Error saving analytics: {e}")

    def log_session(self, api_key: str, result: Dict):
        entry = {
            "timestamp": time.time(),
            "iso_time": datetime.utcnow().isoformat(),
            "api_key": api_key,
            "score": result.get("score"),
            "decision": result.get("decision"),
            "agent_type": result.get("agent_type"),
            "confidence": result.get("confidence"),
            "latency": result.get("latency_ms")
        }
        self.sessions.append(entry)
        self._save()

    def get_stats(self, api_key: Optional[str] = None) -> Dict:
        relevant = self.sessions
        if api_key:
            relevant = [s for s in self.sessions if s["api_key"] == api_key]
        
        if not relevant:
            return {
                "total_sessions": 0,
                "bot_ratio": 0,
                "avg_confidence": 0,
                "decisions": {}
            }

        decisions: Dict[str, int] = {}
        total_conf = 0.0
        bots = 0
        for s in relevant:
            d = str(s.get("decision", "UNKNOWN"))
            decisions[d] = decisions.get(d, 0) + 1
            total_conf += float(s.get("confidence", 0.0))
            if d in ["BLOCK", "CHALLENGE"]:
                bots += 1

        return {
            "total_sessions": len(relevant),
            "bot_ratio": bots / len(relevant),
            "avg_confidence": total_conf / len(relevant),
            "decisions": decisions,
            "last_active": relevant[-1]["iso_time"] if relevant else None
        }
