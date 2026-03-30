import joblib
import torch
import json
import numpy as np
import os
import sys

# Ensure root is in path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

try:
    from bot_detector.models.rule_engine import RuleEngine
    from bot_detector.models.train_transformer import MouseTransformer, MAX_SEQ_LEN
    from bot_detector.features.extractor import extract_all_features, FEATURE_NAMES
except ImportError:
    from models.rule_engine import RuleEngine
    from models.train_transformer import MouseTransformer, MAX_SEQ_LEN
    from features.extractor import extract_all_features, FEATURE_NAMES

class BotDetector:
    def __init__(self,
                 xgb_path='bot_detector/models/xgb_model.pkl',
                 scaler_path='bot_detector/models/xgb_scaler.pkl',
                 transformer_path='bot_detector/models/transformer_model.pt'):
        self.rules = RuleEngine()
        
        # Paths might be different if running from inside bot_detector
        if not os.path.exists(xgb_path):
            xgb_path = xgb_path.replace('bot_detector/', '')
            scaler_path = scaler_path.replace('bot_detector/', '')
            transformer_path = transformer_path.replace('bot_detector/', '')
            
        self.xgb = joblib.load(xgb_path)
        self.scaler = joblib.load(scaler_path)
        self.transformer = MouseTransformer()
        self.transformer.load_state_dict(torch.load(transformer_path, map_location='cpu'))
        self.transformer.eval()

    def predict(self, events: list, target_x=640, target_y=360) -> dict:
        """
        Full cascade prediction.
        """
        # Feature extraction
        features = extract_all_features(events, target_x, target_y)
        
        # 1. Rules stage
        rule_score = self.rules.score(features)
        if rule_score is not None:
            return {
                'score': float(rule_score),
                'stage': 'rules',
                'triggered_rules': self.rules.explain(features),
                'xgb_score': None,
                'transformer_score': None,
                'confidence': 'high' if rule_score > 0.5 else 'medium'
            }
            
        # 2. XGBoost stage
        # Need to ensure features are passed in correct order
        feat_vals = [features.get(f, 0.0) for f in FEATURE_NAMES]
        feat_scaled = self.scaler.transform([feat_vals])
        xgb_prob = float(self.xgb.predict_proba(feat_scaled)[:, 1][0])
        
        # If XGBoost is very confident, short-circuit
        if xgb_prob > 0.9 or xgb_prob < 0.1:
            return {
                'score': xgb_prob,
                'stage': 'xgboost',
                'triggered_rules': [],
                'xgb_score': xgb_prob,
                'transformer_score': None,
                'confidence': 'high'
            }

        # 3. Transformer stage (for ambiguous cases)
        # Prepare sequence
        mm_events = [e for e in events if e['ev'] == 'mm']
        seq = []
        if mm_events:
            last_t, last_x, last_y = mm_events[0]['t'], mm_events[0]['x'], mm_events[0]['y']
            for e in mm_events:
                dt = (e['t'] - last_t) / 1000.0
                x_norm = e['x'] / 1280.0
                y_norm = e['y'] / 720.0
                vx = (e['x'] - last_x) / (e['t'] - last_t + 1e-6) / 500.0
                vy = (e['y'] - last_y) / (e['t'] - last_t + 1e-6) / 500.0
                seq.append([dt, x_norm, y_norm, vx, vy])
                last_t, last_x, last_y = e['t'], e['x'], e['y']
                
        seq = seq[:MAX_SEQ_LEN]
        mask = [False] * len(seq) + [True] * (MAX_SEQ_LEN - len(seq))
        while len(seq) < MAX_SEQ_LEN:
            seq.append([0, 0, 0, 0, 0])
            
        seq_tensor = torch.FloatTensor([seq])
        mask_tensor = torch.BoolTensor([mask])
        
        with torch.no_grad():
            transformer_prob = float(self.transformer(seq_tensor, mask_tensor).numpy()[0][0])
            
        # Weighted ensemble
        final_score = 0.4 * xgb_prob + 0.6 * transformer_prob
        
        return {
            'score': final_score,
            'stage': 'ensemble',
            'triggered_rules': [],
            'xgb_score': xgb_prob,
            'transformer_score': transformer_prob,
            'confidence': 'medium'
        }

    def predict_batch(self, sessions: list) -> list:
        return [self.predict(s['events']) for s in sessions]
