import pytest
import numpy as np
from features.extractor import *

class TestVelocityFeatures:
    def test_constant_velocity_bot_has_zero_cv(self):
        """Naive bot: constant spacing -> vel_cv should be near 0"""
        t = np.arange(0, 500, 16).astype(float)
        x = np.linspace(0, 640, len(t))
        y = np.linspace(0, 360, len(t))
        feats = compute_velocity_features(t, x, y)
        assert feats['vel_cv'] < 0.05, f"Expected near-zero CV, got {feats['vel_cv']}"

    def test_human_velocity_has_nonzero_cv(self):
        """Human: accelerating movement -> vel_cv > 0.2"""
        T = 1000.0
        ts = np.linspace(0, T, 60)
        tau = ts / T
        # min jerk
        x = 640 * (10*tau**3 - 15*tau**4 + 6*tau**5)
        y = 360 * (10*tau**3 - 15*tau**4 + 6*tau**5)
        feats = compute_velocity_features(ts, x, y)
        assert feats['vel_cv'] > 0.2, f"Expected high CV for human movement, got {feats['vel_cv']}"

    def test_empty_segment_returns_zeros(self):
        t, x, y = np.array([0.0]), np.array([0.0]), np.array([0.0])
        feats = compute_velocity_features(t, x, y)
        assert all(v == 0.0 for v in feats.values())

class TestJerkFeatures:
    def test_linear_path_has_zero_jerk(self):
        """Straight line at constant speed has zero jerk"""
        t = np.arange(0, 400, 16).astype(float)
        x = np.linspace(0, 400, len(t))
        y = np.linspace(0, 0, len(t))
        feats = compute_jerk_features(t, x, y)
        assert feats['jerk_mean'] < 0.001

class TestSpatialFeatures:
    def test_straight_line_curvature_is_one(self):
        t = np.linspace(0, 1000, 50)
        x = np.linspace(0, 640, 50)
        y = np.linspace(0, 0, 50)
        feats = compute_spatial_features(t, x, y)
        assert abs(feats['curvature'] - 1.0) < 0.01

    def test_curved_path_curvature_greater_than_one(self):
        t = np.linspace(0, 1000, 50)
        x = np.linspace(0, 640, 50)
        y = np.sin(np.linspace(0, np.pi, 50)) * 100
        feats = compute_spatial_features(t, x, y)
        assert feats['curvature'] > 1.0

class TestTemporalFeatures:
    def test_constant_timing_has_zero_dt_cv(self):
        """dt_cv is the #1 bot signal - naive bots have exact 16ms intervals"""
        t = np.arange(0, 500, 16).astype(float)
        x = np.linspace(0, 640, len(t))
        y = np.zeros(len(t))
        feats = compute_temporal_features(t, x, y)
        assert feats['dt_cv'] < 0.01

class TestExtractAllFeatures:
    def test_consistent_schema(self):
        """extract_all_features must always return same keys"""
        events1 = [{'t': i*16, 'ev':'mm', 'x': float(i*10), 'y': float(i*5), 
                    'dx':10.0, 'dy':5.0, 'b':0, 'tgt':'BODY'} for i in range(30)]
        events2 = [{'t': i*20, 'ev':'mm', 'x': float(i*8), 'y': float(i*3),
                    'dx':8.0, 'dy':3.0, 'b':0, 'tgt':'BODY'} for i in range(15)]
        f1 = extract_all_features(events1)
        f2 = extract_all_features(events2)
        assert set(f1.keys()) == set(f2.keys()), "Schema mismatch between sessions"

    def test_empty_events_returns_zeros(self):
        feats = extract_all_features([])
        assert all(v == 0.0 or v == 0 for v in feats.values())
