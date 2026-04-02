import pandas as pd
import numpy as np
import os

def parse_balabit_csv(csv_text):
    """
    Parses Balabit CSV format: record timestamp,client timestamp,button,state,x,y
    To internal format: {'t': ms, 'x': x, 'y': y, 'type': type, 'btn': btn}
    """
    from io import StringIO
    df = pd.read_csv(StringIO(csv_text))
    
    events = []
    # Use client timestamp for t
    base_t = df['client timestamp'].iloc[0]
    
    for _, row in df.iterrows():
        t_ms = (row['client timestamp'] - base_t) * 1000
        
        state = row['state']
        if state == 'Move': ev = 'mm'
        elif state == 'Pressed': ev = 'md'
        elif state == 'Released': ev = 'mu'
        elif state == 'Drag': ev = 'mm' # Simplification
        else: ev = 'mm'
        
        btn_str = row['button']
        if btn_str == 'Left': btn = 1
        elif btn_str == 'Right': btn = 2
        else: btn = 0
        
        events.append({
            't': float(t_ms),
            'x': int(row['x']),
            'y': int(row['y']),
            'ev': ev,
            'btn': btn
        })
    return events

if __name__ == "__main__":
    # Sample integration test with the chunk I got
    sample = """record timestamp,client timestamp,button,state,x,y
0.0,0.0,NoButton,Move,126,337
0.0,0.0160000000615,NoButton,Move,129,337
0.0,0.0319999998901,NoButton,Move,136,337
0.0,0.0470000000205,NoButton,Move,155,339
0.0,0.063000000082,NoButton,Move,185,340
0.105000019073,0.0779999999795,NoButton,Move,200,338
0.105999946594,0.094000000041,NoButton,Move,219,335
0.105999946594,0.10999999987,NoButton,Move,240,329
0.105999946594,0.141000000061,NoButton,Move,270,320
0.105999946594,0.155999999959,NoButton,Move,281,317"""
    events = parse_balabit_csv(sample)
    print(f"Parsed {len(events)} events.")
    print(events[0])
