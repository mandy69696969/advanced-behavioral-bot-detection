import json
import os

class ConfigManager:
    def __init__(self, config_path: str = "bot_detector/data/settings.json"):
        self.config_path = config_path
        self.settings = {
            "threshold_flag": 0.4,
            "threshold_challenge": 0.6,
            "threshold_block": 0.85,
            "dp_epsilon": 0.1,
            "dp_delta": 1e-5,
            "rate_limit_per_min": 60,
            "enable_transformer": True,
            "enable_privacy": True
        }
        self._load()

    def _load(self):
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r') as f:
                    user_settings = json.load(f)
                    self.settings.update(user_settings)
            except Exception as e:
                print(f"Error loading settings: {e}")

    def save(self):
        try:
            os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
            with open(self.config_path, 'w') as f:
                json.dump(self.settings, f, indent=2)
        except Exception as e:
            print(f"Error saving settings: {e}")

    def get(self, key: str, default=None):
        return self.settings.get(key, default)

    def set(self, key: str, value):
        self.settings[key] = value
        self.save()
