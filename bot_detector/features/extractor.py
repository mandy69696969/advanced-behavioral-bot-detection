import numpy as np
from scipy import stats
from typing import List, Dict, Tuple

def parse_events(raw_events: List[Dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract parallel arrays from event list.
    """
    ts, xs, ys, evs = [], [], [], []
    for e in raw_events:
        ts.append(e.get('t', 0))
        xs.append(e.get('x', 0))
        ys.append(e.get('y', 0))
        evs.append(e.get('ev', ''))
    return np.array(ts), np.array(xs), np.array(ys), np.array(evs)

def segment_movements(events: List[Dict], idle_thresh_ms: float = 500.0) -> List[List[Dict]]:
    """
    Split event stream into movement segments.
    """
    segments = []
    current_segment = []
    last_t = None
    
    for e in events:
        if e['ev'] == 'mm':
            if last_t is not None and (e['t'] - last_t) > idle_thresh_ms:
                if len(current_segment) >= 3:
                    segments.append(current_segment)
                current_segment = []
            current_segment.append(e)
            last_t = e['t']
        elif e['ev'] in ['md', 'cl']:
            if len(current_segment) >= 3:
                segments.append(current_segment)
            current_segment = []
            last_t = None
            
    if len(current_segment) >= 3:
        segments.append(current_segment)
    return segments

def compute_velocity_features(t, x, y) -> Dict:
    if len(t) < 2: return {k: 0.0 for k in ['vel_mean', 'vel_std', 'vel_max', 'vel_min', 'vel_cv', 'vel_skew', 'vel_kurtosis', 'vel_p25', 'vel_p75', 'vel_iqr']}
    
    dt = np.diff(t)
    dt[dt == 0] = 1e-6
    dx = np.diff(x)
    dy = np.diff(y)
    dist = np.sqrt(dx**2 + dy**2)
    vel = dist / dt
    
    mean_v = np.mean(vel)
    std_v = np.std(vel)
    
    return {
        'vel_mean': float(mean_v),
        'vel_std': float(std_v),
        'vel_max': float(np.max(vel)),
        'vel_min': float(np.min(vel)),
        'vel_cv': float(std_v / (mean_v + 1e-6)),
        'vel_skew': float(stats.skew(vel)),
        'vel_kurtosis': float(stats.kurtosis(vel)),
        'vel_p25': float(np.percentile(vel, 25)),
        'vel_p75': float(np.percentile(vel, 75)),
        'vel_iqr': float(np.percentile(vel, 75) - np.percentile(vel, 25)),
    }

def compute_acceleration_features(t, x, y) -> Dict:
    if len(t) < 3: return {k: 0.0 for k in ['acc_mean', 'acc_std', 'acc_max', 'acc_sign_changes', 'acc_cv']}
    
    dt = np.diff(t)
    dt[dt == 0] = 1e-6
    dx = np.diff(x)
    dy = np.diff(y)
    vel = np.sqrt(dx**2 + dy**2) / dt
    
    acc = np.diff(vel) / dt[:-1]
    mean_a = np.mean(acc)
    std_a = np.std(acc)
    
    return {
        'acc_mean': float(mean_a),
        'acc_std': float(std_a),
        'acc_max': float(np.max(acc)),
        'acc_sign_changes': int(np.sum(np.diff(np.sign(acc)) != 0)),
        'acc_cv': float(std_a / (abs(mean_a) + 1e-6)),
    }

def compute_jerk_features(t, x, y) -> Dict:
    if len(t) < 4: return {k: 0.0 for k in ['jerk_mean', 'jerk_std', 'jerk_max', 'jerk_cv']}
    
    dt = np.diff(t)
    dt[dt == 0] = 1e-6
    dx = np.diff(x)
    dy = np.diff(y)
    vel = np.sqrt(dx**2 + dy**2) / dt
    acc = np.diff(vel) / dt[:-1]
    jerk = np.diff(acc) / dt[:-2]
    
    mean_j = np.mean(np.abs(jerk))
    std_j = np.std(jerk)
    
    return {
        'jerk_mean': float(mean_j),
        'jerk_std': float(std_j),
        'jerk_max': float(np.max(jerk)),
        'jerk_cv': float(std_j / (mean_j + 1e-6)),
    }

def compute_angular_features(t, x, y) -> Dict:
    if len(t) < 3: return {k: 0.0 for k in ['ang_vel_mean', 'ang_vel_std', 'ang_vel_max', 'direction_changes']}
    
    dt = np.diff(t)
    dt[dt == 0] = 1e-6
    dx, dy = np.diff(x), np.diff(y)
    angles = np.arctan2(dy, dx)
    
    ang_diff = np.diff(angles)
    ang_diff[ang_diff > np.pi] -= 2*np.pi
    ang_diff[ang_diff < -np.pi] += 2*np.pi
    
    ang_vel = np.abs(ang_diff) / dt[:-1]
    
    return {
        'ang_vel_mean': float(np.mean(ang_vel)) if len(ang_vel) > 0 else 0.0,
        'ang_vel_std': float(np.std(ang_vel)) if len(ang_vel) > 0 else 0.0,
        'ang_vel_max': float(np.max(ang_vel)) if len(ang_vel) > 0 else 0.0,
        'direction_changes': int(np.sum(np.abs(ang_diff) > np.pi/4)) if len(ang_diff) > 0 else 0,
        'ang_jerk_mean': float(np.mean(np.diff(ang_vel) / (dt[:-2] + 1e-6))) if len(dt) > 2 else 0.0
    }

def compute_spatial_features(t, x, y) -> Dict:
    if len(t) < 2: return {k: 0.0 for k in ['curvature', 'path_length', 'displacement', 'efficiency', 'x_range', 'y_range', 'aspect_ratio', 'n_direction_changes', 'straightness_idx', 'max_deviation', 'avg_curvature']}
    
    dx, dy = np.diff(x), np.diff(y)
    dists = np.sqrt(dx**2 + dy**2)
    path_len = np.sum(dists)
    disp = np.sqrt((x[-1] - x[0])**2 + (y[-1] - y[0])**2)
    
    # Max deviation from straight line
    if disp > 1e-6:
        # P1=(x[0], y[0]), P2=(x[-1], y[-1])
        # Line eq: (y1 – y2)x + (x2 – x1)y + (x1y2 – x2y1) = 0
        a = y[0] - y[-1]
        b = x[-1] - x[0]
        c = x[0]*y[-1] - x[-1]*y[0]
        dist_to_line = np.abs(a*x + b*y + c) / np.sqrt(a**2 + b**2)
        max_dev = np.max(dist_to_line)
    else:
        max_dev = 0.0

    x_range = np.max(x) - np.min(x)
    y_range = np.max(y) - np.min(y)
    
    angles = np.arctan2(dy, dx)
    ang_diff = np.diff(angles)
    ang_diff[ang_diff > np.pi] -= 2*np.pi
    ang_diff[ang_diff < -np.pi] += 2*np.pi
    
    # Curvature: d_theta / d_s
    if len(ang_diff) > 0:
        curv = np.abs(ang_diff) / (dists[:-1] + 1e-6)
        avg_curv = float(np.mean(curv))
    else:
        avg_curv = 0.0
    
    return {
        'curvature': float(path_len / (disp + 1e-6)),
        'path_length': float(path_len),
        'displacement': float(disp),
        'efficiency': float(disp / (path_len + 1e-6)),
        'x_range': float(x_range),
        'y_range': float(y_range),
        'aspect_ratio': float(x_range / (y_range + 1e-6)),
        'n_direction_changes': int(np.sum(np.abs(ang_diff) > np.pi/8)) if len(ang_diff) > 0 else 0,
        'straightness_idx': float(1 - (path_len - disp) / (path_len + 1e-6)),
        'max_deviation': float(max_dev),
        'avg_curvature': avg_curv
    }

def compute_temporal_features(t, x, y) -> Dict:
    if len(t) < 2: return {k: 0.0 for k in ['duration_ms', 'n_events', 'dt_mean', 'dt_std', 'dt_cv', 'dt_min', 'dt_max', 'dt_skew', 'dt_kurtosis', 'sampling_rate', 'pause_frequency']}
    
    dt = np.diff(t)
    dt_mean = np.mean(dt)
    dt_std = np.std(dt)
    
    # Pauses (>100ms)
    pauses = np.sum(dt > 100)
    duration_s = (t[-1] - t[0]) / 1000.0
    
    return {
        'duration_ms': float(t[-1] - t[0]),
        'n_events': int(len(t)),
        'dt_mean': float(dt_mean),
        'dt_std': float(dt_std),
        'dt_cv': float(dt_std / (dt_mean + 1e-6)),
        'dt_min': float(np.min(dt)),
        'dt_max': float(np.max(dt)),
        'dt_skew': float(stats.skew(dt)),
        'dt_kurtosis': float(stats.kurtosis(dt)),
        'sampling_rate': float(1000 / (dt_mean + 1e-6)),
        'pause_frequency': float(pauses / (duration_s + 1e-6))
    }

def compute_fitts_residual(t, x, y, target_x=640, target_y=360, target_w=30) -> Dict:
    if len(t) < 2: return {'fitts_residual': 0.0, 'fitts_ratio': 0.0}
    
    dist = np.sqrt((target_x - x[0])**2 + (target_y - y[0])**2)
    if dist < 1: dist = 1
    predicted_time = 100 + 150 * np.log2(2 * dist / target_w)
    actual_time = t[-1] - t[0]
    
    return {
        'fitts_residual': float(actual_time - predicted_time),
        'fitts_ratio': float(actual_time / (predicted_time + 1e-6))
    }

def compute_session_features(events: List[Dict]) -> Dict:
    if not events: return {k: 0.0 for k in ['total_events', 'total_duration_ms', 'n_clicks', 'n_segments', 'idle_ratio', 'click_rate', 'scroll_events', 'mean_segment_duration', 'std_segment_duration', 'mean_curvature_across_segs', 'std_curvature_across_segs', 'mean_vel_cv_across_segs', 'std_vel_cv_across_segs', 'mean_dt_cv_across_segs', 'has_idle', 'first_event_type_mm', 'session_entropy_x', 'session_entropy_y']}
    
    t, x, y, evs = parse_events(events)
    segments = segment_movements(events)
    
    n_clicks = np.sum((evs == 'cl') | (evs == 'md'))
    n_scroll = np.sum(evs == 'sc')
    
    total_dur = t[-1] - t[0] if len(t) > 0 else 0
    
    # Idle ratio
    dt = np.diff(t) if len(t) > 1 else np.array([])
    total_idle = np.sum(dt[dt > 500])
    
    # Curvature across segments
    curvatures = []
    vel_cvs = []
    dt_cvs = []
    seg_durs = []
    for seg in segments:
        st, sx, sy, _ = parse_events(seg)
        curvatures.append(compute_spatial_features(st, sx, sy)['curvature'])
        vel_cvs.append(compute_velocity_features(st, sx, sy)['vel_cv'])
        dt_cvs.append(compute_temporal_features(st, sx, sy)['dt_cv'])
        seg_durs.append(st[-1] - st[0])
        
    # Entropy
    hist_x, _ = np.histogram(x, bins=20, range=(0, 1280))
    hist_y, _ = np.histogram(y, bins=20, range=(0, 720))
    entropy_x = stats.entropy(hist_x + 1e-10)
    entropy_y = stats.entropy(hist_y + 1e-10)

    res = {
        'total_events': int(len(events)),
        'total_duration_ms': float(total_dur),
        'n_clicks': int(n_clicks),
        'n_segments': int(len(segments)),
        'idle_ratio': float(total_idle / (total_dur + 1e-6)),
        'click_rate': float(n_clicks / (total_dur / 1000 + 1e-6)),
        'scroll_events': int(n_scroll),
        'mean_segment_duration': float(np.mean(seg_durs)) if seg_durs else 0.0,
        'std_segment_duration': float(np.std(seg_durs)) if seg_durs else 0.0,
        'mean_curvature_across_segs': float(np.mean(curvatures)) if curvatures else 0.0,
        'std_curvature_across_segs': float(np.std(curvatures)) if curvatures else 0.0,
        'mean_vel_cv_across_segs': float(np.mean(vel_cvs)) if vel_cvs else 0.0,
        'std_vel_cv_across_segs': float(np.std(vel_cvs)) if vel_cvs else 0.0,
        'mean_dt_cv_across_segs': float(np.mean(dt_cvs)) if dt_cvs else 0.0,
        'has_idle': int(total_idle > 0),
        'first_event_type_mm': int(evs[0] == 'mm') if len(evs) > 0 else 0,
        'session_entropy_x': float(entropy_x),
        'session_entropy_y': float(entropy_y),
    }
    return res

def extract_all_features(events: List[Dict], target_x=640, target_y=360) -> Dict:
    if not events or len(events) < 5:
        # Generate dummy keys based on expected output
        dummy = compute_session_features([])
        # Also need segment features (mean/std)
        seg_dummy = {**compute_velocity_features([], [], []),
                     **compute_acceleration_features([], [], []),
                     **compute_jerk_features([], [], []),
                     **compute_angular_features([], [], []),
                     **compute_spatial_features([], [], []),
                     **compute_temporal_features([], [], []),
                     **compute_fitts_residual([], [], [])}
        for k in seg_dummy:
            dummy[f"{k}_seg_mean"] = 0.0
            dummy[f"{k}_seg_std"] = 0.0
        return dummy

    # Session features
    final_feats = compute_session_features(events)
    
    # Segment aggregations
    segments = segment_movements(events)
    seg_feat_list = []
    for seg in segments:
        st, sx, sy, _ = parse_events(seg)
        s_feats = {
            **compute_velocity_features(st, sx, sy),
            **compute_acceleration_features(st, sx, sy),
            **compute_jerk_features(st, sx, sy),
            **compute_angular_features(st, sx, sy),
            **compute_spatial_features(st, sx, sy),
            **compute_temporal_features(st, sx, sy),
            **compute_fitts_residual(st, sx, sy, target_x, target_y)
        }
        seg_feat_list.append(s_feats)
        
    if seg_feat_list:
        keys = seg_feat_list[0].keys()
        for k in keys:
            vals = [f[k] for f in seg_feat_list]
            final_feats[f"{k}_seg_mean"] = float(np.mean(vals))
            final_feats[f"{k}_seg_std"] = float(np.std(vals))
    else:
        # Same as dummy above
        seg_keys = list(compute_velocity_features([],[],[]).keys()) + \
                   list(compute_acceleration_features([],[],[]).keys()) + \
                   list(compute_jerk_features([],[],[]).keys()) + \
                   list(compute_angular_features([],[],[]).keys()) + \
                   list(compute_spatial_features([],[],[]).keys()) + \
                   list(compute_temporal_features([],[],[]).keys()) + \
                   ['fitts_residual', 'fitts_ratio']
        for k in seg_keys:
            final_feats[f"{k}_seg_mean"] = 0.0
            final_feats[f"{k}_seg_std"] = 0.0
            
    # Clean up NaNs and Infs
    for k, v in final_feats.items():
        if not np.isfinite(v):
            final_feats[k] = 0.0
            
    return final_feats

# Sample FEATURE_NAMES
_sample_feats = extract_all_features([{'t': i*16, 'ev':'mm', 'x':i, 'y':i} for i in range(10)])
FEATURE_NAMES = sorted(list(_sample_feats.keys()))
