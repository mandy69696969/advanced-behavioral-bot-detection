import hashlib
import json

class DeviceFingerprint:
    def __init__(self):
        pass

    def generate(self, fp_data: dict) -> str:
        """
        Generate a stable fingerprint from device signals.
        """
        # Canonicalize the data
        canonical = {
            "screen": f"{fp_data.get('screen_w')}x{fp_data.get('screen_h')}",
            "ua": fp_data.get('ua', ''),
            "tz": fp_data.get('tz', ''),
            "lang": fp_data.get('lang', ''),
            "hardware": f"{fp_data.get('cores')}-{fp_data.get('mem')}"
        }
        
        fp_string = json.dumps(canonical, sort_keys=True)
        return hashlib.sha256(fp_string.encode()).hexdigest()

    def analyze_risk(self, fp_data: dict) -> float:
        """
        Calculate a risk score based on fingerprint anomalies.
        """
        risk = 0.0
        # Example: Headless browsers often have specific UA or lack hardware info
        ua = fp_data.get('ua', '').lower()
        if "headless" in ua or "selenium" in ua or "puppeteer" in ua:
            risk += 0.8
            
        if fp_data.get('cores') == 0:
            risk += 0.2
            
        return min(1.0, risk)
