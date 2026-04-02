import hashlib

class Anonymizer:
    @staticmethod
    def hash_session(session_id: str) -> str:
        return hashlib.sha256(session_id.encode()).hexdigest()

    @staticmethod
    def mask_ip(ip: str) -> str:
        parts = ip.split('.')
        if len(parts) == 4:
            return f"{parts[0]}.{parts[1]}.{parts[2]}.0"
        return "0.0.0.0"

    @staticmethod
    def strip_pii(data: dict) -> dict:
        """Remove keys that might contain PII."""
        pii_keys = ['email', 'username', 'password', 'token', 'auth']
        return {k: v for k, v in data.items() if k.lower() not in pii_keys}
