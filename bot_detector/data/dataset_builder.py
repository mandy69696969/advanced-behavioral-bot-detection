import pandas as pd
import numpy as np
import pickle
import json
import os
import sys
from sklearn.model_selection import train_test_split

# Ensure the root of the project is in the path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)
PARENT_DIR = os.path.dirname(ROOT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.append(PARENT_DIR)

try:
    from bot_detector.data.generate_humans import generate_human_dataset
    from bot_detector.data.generate_bots import generate_bot_dataset
    from bot_detector.features.extractor import extract_all_features
except ImportError:
    from data.generate_humans import generate_human_dataset
    from data.generate_bots import generate_bot_dataset
    from features.extractor import extract_all_features

def build_dataset():
    print("Generating human sessions...")
    humans = generate_human_dataset(5000)
    
    # NEW: Integrate Real Data
    real_data_path = 'bot_detector/data/balabit_human_sample.csv'
    if os.path.exists(real_data_path):
        print("Loading real human data from Balabit sample...")
        from bot_detector.data.real_data_importer import parse_balabit_csv
        with open(real_data_path, 'r') as f:
            real_events = parse_balabit_csv(f.read())
            # Split long session into multiple segments to augment
            chunk_size = 30
            for i in range(0, len(real_events) - chunk_size, chunk_size):
                segment = real_events[i : i + chunk_size]
                # Duplicate a few times for stratification stability
                for _ in range(10):
                    humans.append({
                        'events': segment,
                        'label': 0,
                        'archetype': 'real_human_balabit'
                    })
        print(f"Added {len(humans) - 5000} real human segments (augmented).")
    
    print("Generating bot sessions...")
    bots = generate_bot_dataset(1250) # 1250 * 4 = 5000
    
    all_sessions = humans + bots
    
    features_list = []
    labels = []
    archetypes = []
    raw_events_list = []
    
    print(f"Extracting features from {len(all_sessions)} sessions...")
    for i, session in enumerate(all_sessions):
        if i % 1000 == 0:
            print(f"Processed {i} sessions...")
        feats = extract_all_features(session['events'])
        features_list.append(feats)
        labels.append(session['label'])
        archetypes.append(session['archetype'])
        raw_events_list.append(session['events'])
        
    df = pd.DataFrame(features_list)
    df['label'] = labels
    df['archetype'] = archetypes
    
    # 70% train, 15% val, 15% test
    print("Splitting dataset...")
    train_df, temp_df = train_test_split(
        df, test_size=0.3, stratify=df[['label', 'archetype']], random_state=42
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df[['label', 'archetype']], random_state=42
    )
    
    # Save CSVs (tabular features)
    print("Saving CSVs...")
    train_df.to_csv('bot_detector/data/train.csv', index=False)
    val_df.to_csv('bot_detector/data/val.csv', index=False)
    test_df.to_csv('bot_detector/data/test.csv', index=False)
    
    # Save Raw (for transformer)
    print("Saving raw sequences...")
    def save_raw(indices, filename):
        raw_subset = [raw_events_list[i] for i in indices]
        labels_subset = [labels[i] for i in indices]
        with open(filename, 'wb') as f:
            pickle.dump({'events': raw_subset, 'labels': labels_subset}, f)
            
    save_raw(train_df.index, 'bot_detector/data/train_raw.pkl')
    save_raw(val_df.index, 'bot_detector/data/val_raw.pkl')
    save_raw(test_df.index, 'bot_detector/data/test_raw.pkl')
    
    # Distribution
    dist = {
        'train': train_df.groupby(['label', 'archetype']).size().to_dict(),
        'val': val_df.groupby(['label', 'archetype']).size().to_dict(),
        'test': test_df.groupby(['label', 'archetype']).size().to_dict()
    }
    # Convert tuple keys to strings for JSON
    dist_serializable = {k: {str(k2): int(v2) for k2, v2 in v.items()} for k, v in dist.items()}
    
    with open('bot_detector/data/label_distribution.json', 'w') as f:
        json.dump(dist_serializable, f, indent=2)
        
    print(f"Build complete. Feature count: {len(df.columns) - 2}")
    print(f"Train size: {len(train_df)}, Val size: {len(val_df)}, Test size: {len(test_df)}")

if __name__ == "__main__":
    build_dataset()
