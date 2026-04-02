import os
import sys
import json
import torch
import numpy as np
import pandas as pd

# Add the project root to sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from bot_detector.models.ensemble import BotDetector
from bot_detector.data.real_data_importer import parse_balabit_csv
from bot_detector.features.extractor import extract_all_features

def verify_real_behavior():
    print("=== Real-World Data Verification ===")
    
    # 1. Load the real Balabit human data
    real_data_path = 'bot_detector/data/balabit_human_sample.csv'
    if not os.path.exists(real_data_path):
        print(f"Error: {real_data_path} not found.")
        return
    
    with open(real_data_path, 'r') as f:
        csv_text = f.read()
    
    real_events = parse_balabit_csv(csv_text)
    print(f"Loaded {len(real_events)} real mouse events from Balabit Challenge.")
    
    # 2. Initialize the Ensemble (Real ML Model)
    print("Initializing Ensemble (XGBoost + Transformer)...")
    detector = BotDetector()
    
    # 3. Take a segment of real data and score it
    # Real data is usually long, let's take a 100-event window
    test_events = real_events[:100]
    
    print("\nAnalyzing Real Human Segment...")
    result = detector.predict(test_events)
    
    print(f"\n[DETECTION RESULT]")
    print(f"Stage: {result['stage']}")
    print(f"Final Score: {result['score']:.4f} (Low = Human, High = Bot)")
    print(f"Confidence: {result['confidence']:.2%}")
    
    # Interpretation
    risk = "High" if result['score'] > 0.5 else "Low"
    agent = "Bot" if result['score'] > 0.5 else "Human"
    
    print(f"Assessed Risk: {risk}")
    print(f"Classified As: {agent}")
    
    if agent == 'Human' and result['score'] < 0.4:
        print("\n✅ SUCCESS: Real human trajectory correctly identified by ML ensemble.")
    else:
        print("\n⚠️ Note: Real human behavior is erratic. Check rationale.")
        
    if result['triggered_rules']:
        print(f"\n[TRIGGERED RULES]")
        for rule in result['triggered_rules']:
            print(f"- {rule}")
    else:
        print("\n[NO HEURISTIC RULES TRIGGERED]")
        print("Detection based entirely on Kinematic (XGBoost) and Sequence (Transformer) signatures.")

if __name__ == "__main__":
    verify_real_behavior()
