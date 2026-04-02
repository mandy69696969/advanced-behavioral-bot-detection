import time
import json
import os
import uuid
from typing import Dict, Optional

class SaaSManager:
    def __init__(self, storage_path="bot_detector/data/api_keys.json"):
        self.storage_path = storage_path
        self.api_keys = {}
        self.usage = {} # api_key -> count
        self._load()

        # Ensure demo keys exist if empty
        if not self.api_keys:
            self.create_key("demo-user", "pro", "demo-key-123")
            self.create_key("hiringbay", "enterprise", "hiringbay-prod")

    def _load(self):
        if os.path.exists(self.storage_path):
            try:
                with open(self.storage_path, 'r') as f:
                    data = json.load(f)
                    self.api_keys = data.get('keys', {})
                    self.usage = data.get('usage', {})
            except Exception as e:
                print(f"Error loading API keys: {e}")

    def _save(self):
        try:
            os.makedirs(os.path.dirname(self.storage_path), exist_ok=True)
            with open(self.storage_path, 'w') as f:
                json.dump({
                    'keys': self.api_keys,
                    'usage': self.usage,
                    'last_updated': time.time()
                }, f, indent=2)
        except Exception as e:
            print(f"Error saving API keys: {e}")

    def create_key(self, owner: str, plan: str = "free", custom_key: Optional[str] = None) -> str:
        if custom_key:
            api_key = custom_key
        else:
            api_key = f"sk_{str(uuid.uuid4().hex)[:12]}"
        self.api_keys[api_key] = {
            "owner": owner,
            "plan": plan,
            "created_at": time.time()
        }
        if api_key not in self.usage:
            self.usage[api_key] = 0
        self._save()
        return api_key

    def validate_key(self, api_key: str) -> bool:
        return api_key in self.api_keys

    def track_usage(self, api_key: str):
        if api_key not in self.usage:
            self.usage[api_key] = 0
        self.usage[api_key] += 1
        self._save()

    def get_stats(self, api_key: str) -> dict:
        if api_key not in self.api_keys:
            return {}
        return {
            "api_key": api_key,
            "owner": self.api_keys[api_key].get('owner'),
            "plan": self.api_keys[api_key].get('plan'),
            "usage_count": self.usage.get(api_key, 0),
            "timestamp": time.time()
        }
