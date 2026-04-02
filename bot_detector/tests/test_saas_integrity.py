import sys
import os
import json
import time

# Ensure root is in path (parent of bot_detector)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from bot_detector.service.api_keys import SaaSManager
from bot_detector.analytics.analytics_engine import AnalyticsEngine

def test_saas_integrity():
    print("Starting SaaS Integrity Test...")
    
    # 1. Test Key Persistence
    db_path = "bot_detector/data/test_keys.json"
    if os.path.exists(db_path): os.remove(db_path)
    
    manager = SaaSManager(storage_path=db_path)
    key = manager.create_key("test-user", "pro")
    print(f"Created key: {key}")
    
    assert manager.validate_key(key) is True
    assert manager.api_keys[key]["owner"] == "test-user"
    
    # Reload and verify
    manager2 = SaaSManager(storage_path=db_path)
    assert manager2.validate_key(key) is True
    print("✓ API Key Persistence Verified")
    
    # 2. Test Analytics Persistence
    ana_path = "bot_detector/data/test_analytics.json"
    if os.path.exists(ana_path): os.remove(ana_path)
    
    engine = AnalyticsEngine(storage_path=ana_path)
    engine.log_session(key, {"score": 0.95, "decision": "BLOCK", "agent_type": "bot", "confidence": 1.0, "latency_ms": 150})
    engine.log_session(key, {"score": 0.12, "decision": "PASS", "agent_type": "human", "confidence": 0.98, "latency_ms": 120})
    
    stats = engine.get_stats(key)
    assert stats["total_sessions"] == 2
    assert stats["decisions"]["BLOCK"] == 1
    print("✓ Analytics Aggregation Verified")
    
    # Reload and verify
    engine2 = AnalyticsEngine(storage_path=ana_path)
    assert len(engine2.sessions) == 2
    print("✓ Analytics Persistence Verified")
    
    # Cleanup
    if os.path.exists(db_path): os.remove(db_path)
    if os.path.exists(ana_path): os.remove(ana_path)
    
    print("\nSaaS Integrity Test PASSED!")

if __name__ == "__main__":
    test_saas_integrity()
