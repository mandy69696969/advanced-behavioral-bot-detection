import numpy as np
import random
import math
try:
    from data.generate_humans import human_session
except ImportError:
    from generate_humans import human_session

def naive_bot(target_x, target_y, n_steps=30, start_x=0, start_y=0):
    """
    Straight line from (start_x,start_y) to (target_x,target_y).
    Constant inter-event timing of exactly 16ms (60fps lock).
    Zero variation in velocity. Single click at exact center of target.
    """
    events = []
    dx_total = target_x - start_x
    dy_total = target_y - start_y
    
    for i in range(1, n_steps + 1):
        t = i * 16
        tx = start_x + (dx_total * i / n_steps)
        ty = start_y + (dy_total * i / n_steps)
        events.append({
            't': float(t),
            'ev': 'mm',
            'x': float(tx),
            'y': float(ty),
            'b': 0,
            'tgt': 'BODY',
            'dx': float(dx_total / n_steps),
            'dy': float(dy_total / n_steps)
        })
    
    events.append({
        't': float(n_steps * 16 + 100),
        'ev': 'cl',
        'x': float(target_x),
        'y': float(target_y),
        'b': 1,
        'tgt': 'BUTTON',
        'dx': 0.0,
        'dy': 0.0
    })
    return events

def bezier_bot(target_x, target_y, n_steps=40, start_x=None, start_y=None):
    """
    Cubic Bézier curve from start to target.
    Speed profile: sine-wave (slow start, fast middle, slow end).
    Inter-event timing drawn from Normal(mean=16, std=2).
    """
    if start_x is None: start_x = random.randint(0, 1280)
    if start_y is None: start_y = random.randint(0, 720)
    
    cp1_x = start_x + random.randint(50, 150)
    cp1_y = start_y + random.randint(-80, 80)
    cp2_x = target_x - random.randint(50, 150)
    cp2_y = target_y - random.randint(-80, 80)
    
    events = []
    current_x, current_y = start_x, start_y
    t_acc = 0
    
    for i in range(1, n_steps + 1):
        # Sine wave speed profile for progress p
        p = (1 - math.cos(math.pi * i / n_steps)) / 2
        
        tx = (1-p)**3 * start_x + 3*(1-p)**2*p*cp1_x + 3*(1-p)*p**2*cp2_x + p**3*target_x
        ty = (1-p)**3 * start_y + 3*(1-p)**2*p*cp1_y + 3*(1-p)*p**2*cp2_y + p**3*target_y
        
        dt = np.random.normal(16, 2)
        dt = max(8, dt)
        t_acc += dt
        
        events.append({
            't': float(t_acc),
            'ev': 'mm',
            'x': float(tx),
            'y': float(ty),
            'b': 0,
            'tgt': 'BODY',
            'dx': float(tx - current_x),
            'dy': float(ty - current_y)
        })
        current_x, current_y = tx, ty
    
    # Click with small offset
    t_acc += 100
    off = np.random.normal(0, 1.5)
    events.append({
        't': float(t_acc),
        'ev': 'cl',
        'x': float(target_x + off),
        'y': float(target_y + off),
        'b': 1,
        'tgt': 'BUTTON',
        'dx': 0.0,
        'dy': 0.0
    })
    return events

def jittered_bot(target_x, target_y, n_steps=35, start_x=None, start_y=None):
    """
    Straight line path with Gaussian noise added to each (x,y): sigma=4px.
    Inter-event timing: Uniform(12, 20)ms.
    """
    if start_x is None: start_x = random.randint(0, 1280)
    if start_y is None: start_y = random.randint(0, 720)
    
    events = []
    dx_total = target_x - start_x
    dy_total = target_y - start_y
    current_x, current_y = start_x, start_y
    t_acc = 0
    
    for i in range(1, n_steps + 1):
        p = i / n_steps
        tx = start_x + dx_total * p + np.random.normal(0, 4)
        ty = start_y + dy_total * p + np.random.normal(0, 4)
        
        dt = random.uniform(12, 20)
        t_acc += dt
        
        events.append({
            't': float(t_acc),
            'ev': 'mm',
            'x': float(tx),
            'y': float(ty),
            'b': 0,
            'tgt': 'BODY',
            'dx': float(tx - current_x),
            'dy': float(ty - current_y)
        })
        current_x, current_y = tx, ty
    
    t_acc += 100
    off = np.random.normal(0, 5)
    events.append({
        't': float(t_acc),
        'ev': 'cl',
        'x': float(target_x + off),
        'y': float(target_y + off),
        'b': 1,
        'tgt': 'BUTTON',
        'dx': 0.0,
        'dy': 0.0
    })
    return events

def replay_bot(recorded_events, offset_x=None, offset_y=None, time_scale=None):
    """
    Takes a recorded human session and replays it with offset and scaling.
    """
    if offset_x is None: offset_x = random.randint(-20, 20)
    if offset_y is None: offset_y = random.randint(-20, 20)
    if time_scale is None: time_scale = random.uniform(0.9, 1.1)
    
    replayed = []
    for e in recorded_events:
        new_e = e.copy()
        if 'x' in new_e: new_e['x'] += offset_x
        if 'y' in new_e: new_e['y'] += offset_y
        new_e['t'] *= time_scale
        replayed.append(new_e)
    return replayed

def generate_bot_dataset(n_per_archetype=1250):
    dataset = []
    
    # Archetype A: Naive
    for _ in range(n_per_archetype):
        tx, ty = random.randint(100, 1180), random.randint(100, 620)
        sx, sy = random.randint(0, 1280), random.randint(0, 720)
        dataset.append({'events': naive_bot(tx, ty, start_x=sx, start_y=sy), 
                        'label': 1, 'archetype': 'naive'})
        
    # Archetype B: Bezier
    for _ in range(n_per_archetype):
        tx, ty = random.randint(100, 1180), random.randint(100, 620)
        dataset.append({'events': bezier_bot(tx, ty), 
                        'label': 1, 'archetype': 'bezier'})
        
    # Archetype C: Jittered
    for _ in range(n_per_archetype):
        tx, ty = random.randint(100, 1180), random.randint(100, 620)
        dataset.append({'events': jittered_bot(tx, ty), 
                        'label': 1, 'archetype': 'jittered'})
        
    # Archetype D: Replay (needs human sessions as source)
    human_source = []
    for _ in range(n_per_archetype):
        tx, ty = random.randint(100, 1180), random.randint(100, 620)
        human_source.append(human_session(tx, ty))
        
    for h_events in human_source:
        dataset.append({'events': replay_bot(h_events), 
                        'label': 1, 'archetype': 'replay'})
        
    return dataset
