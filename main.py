"""
SPOOFING DETECTION PIPELINE - COMPLETE DEMO
=============================================
This script runs the full pipeline:
  1. Generate synthetic order book data with spoofing episodes
  2. Compute Hawkes-inspired features
  3. Train the price distribution model
  4. Run the spoofing detector
  5. Output analysis results

For real data, replace step 1 with your data loader.
See README.md for data format requirements.
"""

import sys
import json
import numpy as np
import pandas as pd

from synthetic_data import generate_dataset
from features import HawkesFeatureEngine
from model import PriceDistributionModel, SpoofingDetector


def run_pipeline(
    n_events: int = 30000,
    n_spoof_episodes: int = 40,
    seed: int = 42,
    output_json: bool = True
):
    """Run the complete detection pipeline."""
    
    print("=" * 70)
    print("  SPOOFING DETECTION FRAMEWORK")
    print("  Based on Hawkes Process + Neural Network + Profit Analysis")
    print("=" * 70)
    
    # ============================================================
    # STEP 1: Generate Data
    # ============================================================
    print("\n[STEP 1/4] Generating synthetic order book data...")
    events_df = generate_dataset(
        n_events=n_events,
        n_spoof_episodes=n_spoof_episodes,
        seed=seed
    )
    
    # ============================================================
    # STEP 2: Compute Features
    # ============================================================
    print("\n[STEP 2/4] Computing Hawkes-inspired features...")
    feature_engine = HawkesFeatureEngine(
        betas=[1.0, 5.0, 20.0],   # 3 timescales
        gamma=0.5,                  # Spatial decay
        lookback_seconds=5.0        # 5-second window
    )
    
    features_df = feature_engine.compute_features_batch(
        events_df, 
        sample_every_n=15,
        verbose=True
    )
    
    print(f"\nFeature matrix: {features_df.shape[0]} samples × {features_df.shape[1]} columns")
    
    # Show feature stats
    print("\n--- Feature Statistics ---")
    feat_cols = feature_engine.feature_names
    for col in feat_cols[:6]:  # Show first 6
        vals = features_df[col]
        print(f"  {col:35s}  mean={vals.mean():10.2f}  std={vals.std():10.2f}")
    print(f"  ... ({len(feat_cols)} features total)")
    
    # ============================================================
    # STEP 3: Train Model
    # ============================================================
    print("\n[STEP 3/4] Training price distribution model...")
    model = PriceDistributionModel(
        hidden_layers=(64, 32, 16),
        learning_rate=0.001,
        max_iter=300,
        random_state=seed
    )
    
    metrics = model.fit(features_df, verbose=True)
    
    # ============================================================
    # STEP 4: Run Detection
    # ============================================================
    print("\n[STEP 4/4] Running spoofing detection...")
    detector = SpoofingDetector(
        model=model,
        feature_engine=feature_engine,
        size_threshold_percentile=90.0,
        profit_threshold=0.0,
        tick_size=0.01
    )
    
    results_df = detector.scan_for_spoofing(
        events_df, features_df, verbose=True
    )
    
    # ============================================================
    # ANALYSIS
    # ============================================================
    if len(results_df) > 0:
        print("\n" + "=" * 70)
        print("  DETAILED ANALYSIS")
        print("=" * 70)
        
        # Top suspicious events
        suspicious = results_df[results_df['is_suspicious']].sort_values(
            'expected_profit', ascending=False
        )
        
        print(f"\nTop 10 most suspicious events:")
        print("-" * 90)
        print(f"{'Time':>10s} {'Side':>6s} {'Size':>6s} {'Dist':>5s} {'E[Profit]':>10s} "
              f"{'P(Move)':>8s} {'P(Fill)':>8s} {'Actual':>8s}")
        print("-" * 90)
        
        for _, row in suspicious.head(10).iterrows():
            side_str = "BID" if row['fake_side'] == 1 else "ASK"
            actual_str = "SPOOF!" if row['actual_is_spoof'] else "Normal"
            print(f"{row['timestamp']:10.2f} {side_str:>6s} {row['size']:6.0f} "
                  f"{row['fake_distance_ticks']:5.0f} {row['expected_profit']:10.4f} "
                  f"{row['p_favorable_move']:8.4f} {row['p_fake_fill']:8.4f} "
                  f"{actual_str:>8s}")
        
        # Profit distribution comparison
        print("\n--- Expected Profit Distribution ---")
        spoof_profits = results_df[results_df['actual_is_spoof']]['expected_profit']
        normal_profits = results_df[~results_df['actual_is_spoof']]['expected_profit']
        
        if len(spoof_profits) > 0:
            print(f"  Actual spoof events:  mean={spoof_profits.mean():.4f}, "
                  f"median={spoof_profits.median():.4f}, "
                  f"std={spoof_profits.std():.4f}")
        if len(normal_profits) > 0:
            print(f"  Normal events:        mean={normal_profits.mean():.4f}, "
                  f"median={normal_profits.median():.4f}, "
                  f"std={normal_profits.std():.4f}")
        
        # Feature importance (which features differ most between spoof/normal)
        print("\n--- Key Discriminative Features ---")
        if len(spoof_profits) > 0 and len(normal_profits) > 0:
            check_feats = ['size_anomaly', 'cancel_imbalance', 'p_favorable_move', 'p_fake_fill']
            for feat in check_feats:
                if feat in results_df.columns:
                    spoof_val = results_df[results_df['actual_is_spoof']][feat].mean()
                    normal_val = results_df[~results_df['actual_is_spoof']][feat].mean()
                    print(f"  {feat:25s}  Spoof={spoof_val:.4f}  Normal={normal_val:.4f}")
    
    # ============================================================
    # Export results as JSON for dashboard
    # ============================================================
    if output_json and len(results_df) > 0:
        dashboard_data = {
            'summary': {
                'total_events': int(len(events_df)),
                'total_candidates': int(len(results_df)),
                'flagged_suspicious': int(results_df['is_suspicious'].sum()),
                'actual_spoofs_in_candidates': int(results_df['actual_is_spoof'].sum()),
                'true_positives': int(((results_df['is_suspicious']) & (results_df['actual_is_spoof'])).sum()),
                'false_positives': int(((results_df['is_suspicious']) & (~results_df['actual_is_spoof'])).sum()),
                'false_negatives': int(((~results_df['is_suspicious']) & (results_df['actual_is_spoof'])).sum()),
                'true_negatives': int(((~results_df['is_suspicious']) & (~results_df['actual_is_spoof'])).sum()),
            },
            'events': [],
            'feature_importance': [],
            'profit_distribution': {
                'spoof': spoof_profits.tolist() if len(spoof_profits) > 0 else [],
                'normal': normal_profits.tolist() if len(normal_profits) > 0 else [],
            }
        }
        
        # Top events for dashboard
        for _, row in results_df.sort_values('expected_profit', ascending=False).head(50).iterrows():
            dashboard_data['events'].append({
                'timestamp': float(row['timestamp']),
                'time_readable': f"{int(row['timestamp']//3600):02d}:{int((row['timestamp']%3600)//60):02d}:{row['timestamp']%60:.2f}",
                'side': 'BID' if row['fake_side'] == 1 else 'ASK',
                'size': int(row['size']),
                'distance_ticks': int(row['fake_distance_ticks']),
                'expected_profit': float(row['expected_profit']),
                'p_favorable_move': float(row['p_favorable_move']),
                'p_fake_fill': float(row['p_fake_fill']),
                'is_suspicious': bool(row['is_suspicious']),
                'actual_is_spoof': bool(row['actual_is_spoof']),
                'profit_if_fills': float(row['profit_if_fills']),
                'loss_if_fake_fills': float(row['loss_if_fake_fills']),
            })
        
        # Feature stats for dashboard
        spoof_features = features_df[features_df['is_spoof_nearby'] == 1]
        normal_features = features_df[features_df['is_spoof_nearby'] == 0]
        
        key_feats = ['size_anomaly_score', 'large_order_asymmetry', 
                     'order_flow_imbalance', 'cancel_imbalance',
                     'cancel_to_place_ratio_bid', 'cancel_to_place_ratio_ask']
        
        for feat in key_feats:
            if feat in features_df.columns:
                dashboard_data['feature_importance'].append({
                    'name': feat,
                    'spoof_mean': float(spoof_features[feat].mean()) if len(spoof_features) > 0 else 0,
                    'normal_mean': float(normal_features[feat].mean()) if len(normal_features) > 0 else 0,
                })
        
        with open('results.json', 'w') as f:
            json.dump(dashboard_data, f, indent=2)
        
        print(f"\nResults saved to results.json")
    
    return results_df, events_df, features_df


if __name__ == "__main__":
    results_df, events_df, features_df = run_pipeline()
