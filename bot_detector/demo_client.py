import httpx
import time
import uuid
import sys
import os

# Import generators (assuming they are in the parent directory of this script's location)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.generate_humans import human_session
from data.generate_bots import naive_bot, bezier_bot

API_URL = "http://localhost:8000/v1/score"

def run_demo():
    print("=== Bot Detector Demo ===")
    
    sessions = [
        ("Human User 1", human_session(1920, 1080)),
        ("Human User 2", human_session(1920, 1080)),
        ("Naive Bot", naive_bot(1920, 1080)),
        ("Bezier Bot", bezier_bot(1920, 1080))
    ]
    
    for label, events in sessions:
        session_id = str(uuid.uuid4())
        print(f"Testing {label} (Session: {session_id[:8]})...")
        
        payload = {
            "session_id": session_id,
            "events": events,
            "target_x": 960,
            "target_y": 540
        }
        
        try:
            response = httpx.post(API_URL, json=payload, timeout=10.0)
            if response.status_code == 200:
                data = response.json()
                score = data['score']
                action = data['action']
                latency = data['latency_ms']
                print(f"  Result: {action} (Score: {score:.4f})")
                print(f"  Stage: {data['stage']}")
                print(f"  Latency: {latency:.2f}ms")
            else:
                print(f"  Error: API returned {response.status_code}: {response.text}")
        except Exception as e:
            print(f"  Error: Could not connect to API: {e}")
        print("-" * 40)

if __name__ == "__main__":
    run_demo()
