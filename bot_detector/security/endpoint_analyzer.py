class EndpointAnalyzer:
    def __init__(self):
        self.stats = {
            "/v1/score": {"hits": 0, "blocks": 0},
            "/v1/login": {"hits": 0, "blocks": 0}
        }

    def analyze(self, path: str, result: dict) -> dict:
        if path not in self.stats:
            self.stats[path] = {"hits": 0, "blocks": 0}
            
        self.stats[path]["hits"] += 1
        if result.get('action') == 'block':
            self.stats[path]["blocks"] += 1
            
        risk = 0.0
        if self.stats[path]["hits"] > 0:
            risk = self.stats[path]["blocks"] / self.stats[path]["hits"]
            
        return {
            "path": path,
            "risk_score": risk,
            "attack_rate": risk
        }
