import numpy as np
import random
import math

def human_session(target_x, target_y, start_x=None, start_y=None, 
                  screen_w=1280, screen_h=720):
    """
    Simulate human mouse movement using minimum-jerk trajectory model.
    """
    if start_x is None: start_x = random.randint(0, screen_w)
    if start_y is None: start_y = random.randint(0, screen_h)
    
    events = []
    current_x, current_y = start_x, start_y
    t_start = 0

    # Fitts' Law for duration
    dist = math.sqrt((target_x - start_x)**2 + (target_y - start_y)**2)
    if dist < 1: dist = 1
    w = 30 # target width
    a, b = 100, 150
    T = a + b * math.log2(2 * dist / w)
    T = max(200, T)
    T += np.random.normal(0, max(1.0, T * 0.1))
    T = max(100, T)

    # Minimum jerk profile
    def min_jerk(t, T, x0, xf):
        tau = t / T
        return x0 + (xf - x0) * (10 * tau**3 - 15 * tau**4 + 6 * tau**5)

    # Sampling rate (approx 60Hz)
    mean_dt = 1000 / random.uniform(59, 61)
    sigma = 0.15
    mu = math.log(mean_dt) - (sigma**2) / 2

    t = 0
    while t < T:
        dt = np.random.lognormal(mu, sigma)
        dt = np.clip(dt, 8, 50)
        t += dt
        if t > T: t = T
        
        tx = min_jerk(t, T, start_x, target_x)
        ty = min_jerk(t, T, start_y, target_y)
        
        # Add physiological tremor (8-12Hz)
        freq = random.uniform(8, 12)
        amp = random.uniform(0.5, 2.0) # Increased jitter
        tx += amp * math.sin(2 * math.pi * freq * t / 1000 + random.random())
        ty += amp * math.sin(2 * math.pi * freq * t / 1000 + random.random())
        
        # Add random micro-jitter
        tx += np.random.normal(0, 0.2)
        ty += np.random.normal(0, 0.2)
        
        events.append({
            't': float(t_start + t),
            'ev': 'mm',
            'x': float(tx),
            'y': float(ty),
            'b': 0,
            'tgt': 'BODY',
            'dx': float(tx - current_x),
            'dy': float(ty - current_y)
        })
        current_x, current_y = tx, ty

    # Micro-corrections (85% of movement)
    if random.random() < 0.3:
        for _ in range(random.randint(1, 3)):
            sub_dist = random.uniform(2, 15)
            sub_dur = random.uniform(50, 150)
            angle = random.uniform(0, 2 * math.pi)
            st_x, st_y = current_x, current_y
            en_x = st_x + sub_dist * math.cos(angle)
            en_y = st_y + sub_dist * math.sin(angle)
            
            st_t = t
            sub_t = 0
            while sub_t < sub_dur:
                dt = np.random.lognormal(mu, sigma)
                dt = np.clip(dt, 8, 50)
                sub_t += dt
                if sub_t > sub_dur: sub_t = sub_dur
                
                tx = min_jerk(sub_t, sub_dur, st_x, en_x)
                ty = min_jerk(sub_t, sub_dur, st_y, en_y)
                
                events.append({
                    't': float(t_start + st_t + sub_t),
                    'ev': 'mm',
                    'x': float(tx),
                    'y': float(ty),
                    'b': 0,
                    'tgt': 'BODY',
                    'dx': float(tx - current_x),
                    'dy': float(ty - current_y)
                })
                current_x, current_y = tx, ty
            t += sub_dur

    # Pre-click dwell
    dwell = random.uniform(80, 250)
    t += dwell
    
    # Click
    off_x = np.random.normal(0, 3)
    off_y = np.random.normal(0, 3)
    events.append({
        't': float(t_start + t),
        'ev': 'md',
        'x': float(target_x + off_x),
        'y': float(target_y + off_y),
        'b': 1,
        'tgt': 'BUTTON',
        'dx': 0.0,
        'dy': 0.0
    })
    
    # Click duration
    click_dur = random.uniform(60, 180)
    t += click_dur
    events.append({
        't': float(t_start + t),
        'ev': 'mu',
        'x': float(target_x + off_x),
        'y': float(target_y + off_y),
        'b': 0,
        'tgt': 'BUTTON',
        'dx': 0.0,
        'dy': 0.0
    })
    
    return events

def generate_human_dataset(n_sessions=5000):
    dataset = []
    for i in range(n_sessions):
        target_x = random.randint(100, 1180)
        target_y = random.randint(100, 620)
        
        session_events = human_session(target_x, target_y)
        
        # 30% have multiple movements
        if random.random() < 0.3:
            num_extra = random.randint(1, 3)
            for _ in range(num_extra):
                # 20% chance of idle
                if random.random() < 0.2:
                    idle = random.uniform(500, 3000)
                    last_t = session_events[-1]['t']
                    # Just wait, no events
                else:
                    last_t = session_events[-1]['t']
                    start_x, start_y = session_events[-1]['x'], session_events[-1]['y']
                    new_target_x = random.randint(100, 1180)
                    new_target_y = random.randint(100, 620)
                    extra_events = human_session(new_target_x, new_target_y, start_x, start_y)
                    # Offset time
                    for e in extra_events:
                        e['t'] += last_t
                    session_events.extend(extra_events)
        
        dataset.append({'events': session_events, 'label': 0, 'archetype': 'human'})
    return dataset

if __name__ == "__main__":
    import json
    data = generate_human_dataset(2)
    print(json.dumps(data, indent=2))
