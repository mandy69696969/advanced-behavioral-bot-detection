import xgboost as xgb
import pandas as pd
import numpy as np
import os
import sys
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
import joblib
import json

def train():
    print("Loading data...")
    try:
        train_df = pd.read_csv('bot_detector/data/train.csv')
        val_df = pd.read_csv('bot_detector/data/val.csv')
    except FileNotFoundError:
        # Try relative to script
        train_df = pd.read_csv('data/train.csv')
        val_df = pd.read_csv('data/val.csv')

    # Separate X, y
    y_train = train_df['label']
    y_val = val_df['label']
    
    # Drop non-feature columns
    X_train = train_df.drop(columns=['label', 'archetype'])
    X_val = val_df.drop(columns=['label', 'archetype'])
    
    feature_names = X_train.columns.tolist()
    
    # Scaling
    print("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Save scaler
    joblib.dump(scaler, 'bot_detector/models/xgb_scaler.pkl')
    
    # Class weights
    neg = np.sum(y_train == 0)
    pos = np.sum(y_train == 1)
    scale_pos_weight = neg / pos if pos > 0 else 1.0
    
    print(f"Training XGBoost (scale_pos_weight={scale_pos_weight})...")
    model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.7,
        scale_pos_weight=scale_pos_weight,
        eval_metric='auc',
        early_stopping_rounds=30,
        random_state=42
    )
    
    model.fit(
        X_train_scaled, y_train,
        eval_set=[(X_val_scaled, y_val)],
        verbose=True
    )
    
    # Evaluate
    print("Evaluating...")
    probs = model.predict_proba(X_val_scaled)[:, 1]
    auc = roc_auc_score(y_val, probs)
    preds = (probs > 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y_val, preds, average='binary')
    
    print(f"AUC: {auc:.4f}")
    print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
    
    # Feature importance
    importances = model.feature_importances_
    feat_imp = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
    print("\nTop 15 Features:")
    for f, imp in feat_imp[:15]:
        print(f"  {f}: {imp:.4f}")
        
    # Save model
    joblib.dump(model, 'bot_detector/models/xgb_model.pkl')
    
    metrics = {
        'auc': float(auc),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'threshold': 0.5,
        'n_train': int(len(train_df)),
        'n_val': int(len(val_df)),
        'best_iteration': int(model.best_iteration)
    }
    with open('bot_detector/models/xgb_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
        
    if auc < 0.90:
        print("WARNING: AUC is below target threshold!")

if __name__ == "__main__":
    train()
