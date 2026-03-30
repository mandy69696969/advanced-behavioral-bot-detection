class RuleEngine:
    RULES = [
        ('mean_dt_cv_across_segs',    'lt', 0.02,   1.0),
        ('jerk_mean_seg_mean',        'lt', 0.0005, 1.0),
        ('curvature_seg_mean',        'lt', 1.001,  1.0),
        ('vel_cv_seg_mean',           'lt', 0.03,   1.0),
        ('sampling_rate_seg_mean',    'gt', 200.0,  1.0),
        ('session_entropy_x',         'lt', 0.5,    1.0),
        ('total_events',              'lt', 5,      1.0),
    ]
    
    def score(self, features: dict):
        # Implement rules
        for feat_name, op, thresh, result in self.RULES:
            val = features.get(feat_name, None)
            if val is None:
                continue
            if op == 'lt' and val < thresh:
                return float(result)
            if op == 'gt' and val > thresh:
                return float(result)

        # Special case: no interaction bot
        if features.get('n_clicks', 0) == 0 and features.get('total_duration_ms', 0) > 2000:
            return 1.0
            
        return None
    
    def explain(self, features: dict) -> list:
        triggered = []
        for feat_name, op, thresh, result in self.RULES:
            val = features.get(feat_name, None)
            if val is None: continue
            if (op == 'lt' and val < thresh) or (op == 'gt' and val > thresh):
                triggered.append(f"{feat_name} {op} {thresh} (val={val})")
        
        if features.get('n_clicks', 0) == 0 and features.get('total_duration_ms', 0) > 2000:
            triggered.append("Zero interaction in >2000ms")
            
        return triggered
