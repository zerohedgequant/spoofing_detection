"""
HAWKES-INSPIRED FEATURE ENGINEERING
=====================================
This module computes the features that summarize the state of order flow
at any point in time. These are the INPUTS to the neural network.

The key idea: for each event type and side, compute an exponentially-weighted
sum of recent activity, where each event's contribution depends on:
  1. Its SIZE (bigger orders matter more)
  2. Its DISTANCE from the best price (closer = more impactful)
  3. Its RECENCY (more recent = more relevant)

Feature(t) = Σ_i  size_i × exp(-γ × distance_i) × exp(-β × (t - t_i))

This captures the same information a Hawkes process would, but as a
fixed-dimensional feature vector you can feed to any ML model.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional


class HawkesFeatureEngine:
    """
    Computes Hawkes-inspired features from order book event data.
    
    Features computed (for each parameter set):
        - bid_limit_intensity:   Recent bid-side limit order activity
        - ask_limit_intensity:   Recent ask-side limit order activity  
        - bid_cancel_intensity:  Recent bid-side cancellation activity
        - ask_cancel_intensity:  Recent ask-side cancellation activity
        - bid_market_intensity:  Recent buy market order activity
        - ask_market_intensity:  Recent sell market order activity
        - order_flow_imbalance:  (bid_total - ask_total) / (bid_total + ask_total)
        - cancel_imbalance:      Asymmetry in cancellation activity
        - size_ratio:            Ratio of max order size to median (detects outlier sizes)
        - spread:                Current bid-ask spread
        - midprice_return:       Recent midprice change
    
    Parameters
    ----------
    betas : list of float
        Decay rates for the exponential kernel. Multiple values create
        features at different timescales (fast β = short memory, slow β = long memory).
        Example: [1.0, 5.0, 20.0] gives you 3 timescales.
    
    gamma : float
        Spatial decay rate. Controls how fast the weight drops off with
        distance from the best price.
        
    lookback_seconds : float
        Maximum lookback window. Events older than this are ignored entirely
        (for computational efficiency).
    """
    
    def __init__(
        self,
        betas: List[float] = [1.0, 5.0, 20.0],
        gamma: float = 0.5,
        lookback_seconds: float = 5.0
    ):
        self.betas = betas
        self.gamma = gamma
        self.lookback_seconds = lookback_seconds
        
        # Feature names
        self.event_categories = [
            ('bid_limit', 1, 1),     # (name, side, event_type)
            ('ask_limit', -1, 1),
            ('bid_cancel', 1, 2),
            ('ask_cancel', -1, 2),
            ('bid_market', 1, 3),
            ('ask_market', -1, 3),
        ]
        
        self.feature_names = []
        for cat_name, _, _ in self.event_categories:
            for beta in self.betas:
                self.feature_names.append(f'{cat_name}_beta{beta}')
        
        # Add derived features
        self.feature_names.extend([
            'order_flow_imbalance',
            'cancel_imbalance', 
            'size_anomaly_score',
            'spread_ticks',
            'midprice_return_5s',
            'large_order_asymmetry',
            'cancel_to_place_ratio_bid',
            'cancel_to_place_ratio_ask',
        ])
    
    def _compute_intensity(
        self,
        current_time: float,
        event_times: np.ndarray,
        event_sizes: np.ndarray,
        event_distances: np.ndarray,
        beta: float
    ) -> float:
        """
        Compute a single Hawkes-inspired intensity value.
        
        intensity = Σ size_i × exp(-γ × d_i) × exp(-β × (t - t_i))
        
        This is the core calculation. Everything else is built on top of this.
        """
        if len(event_times) == 0:
            return 0.0
        
        # Time decay: recent events count more
        dt = current_time - event_times
        time_weights = np.exp(-beta * dt)
        
        # Spatial decay: events near the best price count more
        spatial_weights = np.exp(-self.gamma * event_distances)
        
        # Combine: size × spatial × temporal
        contributions = event_sizes * spatial_weights * time_weights
        
        return float(np.sum(contributions))
    
    def compute_features_at_time(
        self,
        t: float,
        events_df: pd.DataFrame,
    ) -> Dict[str, float]:
        """
        Compute full feature vector at a single point in time.
        
        Parameters
        ----------
        t : float
            Current timestamp
        events_df : pd.DataFrame
            Must have columns: timestamp, event_type, side, size, 
            distance_from_best_ticks, best_bid, best_ask, midprice
        
        Returns
        -------
        dict : Feature name -> value
        """
        # Filter to lookback window
        mask = (events_df['timestamp'] >= t - self.lookback_seconds) & \
               (events_df['timestamp'] < t)
        window = events_df[mask]
        
        features = {}
        
        # Compute intensity features for each category and timescale
        category_intensities = {}
        
        for cat_name, side, event_type in self.event_categories:
            cat_mask = (window['side'] == side) & (window['event_type'] == event_type)
            cat_events = window[cat_mask]
            
            cat_intensities_list = []
            for beta in self.betas:
                if len(cat_events) > 0:
                    intensity = self._compute_intensity(
                        t,
                        cat_events['timestamp'].values,
                        cat_events['size'].values,
                        cat_events['distance_from_best_ticks'].values,
                        beta
                    )
                else:
                    intensity = 0.0
                
                features[f'{cat_name}_beta{beta}'] = intensity
                cat_intensities_list.append(intensity)
            
            # Store sum across timescales for derived features
            category_intensities[cat_name] = sum(cat_intensities_list)
        
        # === DERIVED FEATURES ===
        
        # Order flow imbalance: are buyers or sellers dominating?
        bid_total = (category_intensities['bid_limit'] + 
                     category_intensities['bid_market'])
        ask_total = (category_intensities['ask_limit'] + 
                     category_intensities['ask_market'])
        denom = bid_total + ask_total
        features['order_flow_imbalance'] = (bid_total - ask_total) / denom if denom > 0 else 0.0
        
        # Cancel imbalance: is one side cancelling more?
        cancel_total = (category_intensities['bid_cancel'] + 
                        category_intensities['ask_cancel'])
        features['cancel_imbalance'] = (
            (category_intensities['bid_cancel'] - category_intensities['ask_cancel']) 
            / cancel_total if cancel_total > 0 else 0.0
        )
        
        # Size anomaly: is there an unusually large order?
        if len(window) > 5:
            median_size = window['size'].median()
            max_size = window['size'].max()
            features['size_anomaly_score'] = max_size / median_size if median_size > 0 else 1.0
        else:
            features['size_anomaly_score'] = 1.0
        
        # Spread
        if len(window) > 0:
            last_event = window.iloc[-1]
            spread = last_event['best_ask'] - last_event['best_bid']
            features['spread_ticks'] = spread / 0.01  # Assuming tick=0.01
        else:
            features['spread_ticks'] = 2.0
        
        # Midprice return over lookback
        if len(window) > 1:
            features['midprice_return_5s'] = (
                window.iloc[-1]['midprice'] - window.iloc[0]['midprice']
            )
        else:
            features['midprice_return_5s'] = 0.0
        
        # Large order asymmetry (key spoofing signal!)
        # Compare the total size of large orders (>90th percentile) on each side
        if len(window) > 10:
            size_threshold = window['size'].quantile(0.9)
            large_bids = window[(window['side'] == 1) & (window['size'] >= size_threshold)]['size'].sum()
            large_asks = window[(window['side'] == -1) & (window['size'] >= size_threshold)]['size'].sum()
            total_large = large_bids + large_asks
            features['large_order_asymmetry'] = (
                (large_bids - large_asks) / total_large if total_large > 0 else 0.0
            )
        else:
            features['large_order_asymmetry'] = 0.0
        
        # Cancel-to-place ratio per side
        bid_places = category_intensities['bid_limit']
        bid_cancels = category_intensities['bid_cancel']
        features['cancel_to_place_ratio_bid'] = (
            bid_cancels / bid_places if bid_places > 0 else 0.0
        )
        
        ask_places = category_intensities['ask_limit']
        ask_cancels = category_intensities['ask_cancel']
        features['cancel_to_place_ratio_ask'] = (
            ask_cancels / ask_places if ask_places > 0 else 0.0
        )
        
        return features
    
    def compute_features_batch(
        self,
        events_df: pd.DataFrame,
        sample_times: Optional[np.ndarray] = None,
        sample_every_n: int = 10,
        verbose: bool = True
    ) -> pd.DataFrame:
        """
        Compute features at multiple time points.
        
        Parameters
        ----------
        events_df : pd.DataFrame
            The full event stream
        sample_times : array, optional
            Specific times to compute features. If None, samples every n-th event.
        sample_every_n : int
            If sample_times is None, compute features at every n-th event.
        verbose : bool
            Print progress
        
        Returns
        -------
        pd.DataFrame with feature columns + metadata
        """
        if sample_times is None:
            # Sample at every n-th event (after warmup)
            warmup = max(100, int(len(events_df) * 0.01))
            sample_indices = range(warmup, len(events_df), sample_every_n)
            sample_times = events_df.iloc[list(sample_indices)]['timestamp'].values
        
        results = []
        total = len(sample_times)
        
        for i, t in enumerate(sample_times):
            if verbose and i % 500 == 0:
                print(f"  Computing features: {i}/{total} ({100*i/total:.1f}%)")
            
            feats = self.compute_features_at_time(t, events_df)
            feats['timestamp'] = t
            
            # Add label: was there a spoof event near this time?
            nearby_mask = (
                (events_df['timestamp'] >= t - 0.1) & 
                (events_df['timestamp'] <= t + 0.1)
            )
            feats['is_spoof_nearby'] = int(events_df[nearby_mask]['is_spoof'].any())
            
            # Future midprice change (the target variable)
            future_mask = events_df['timestamp'] >= t
            if future_mask.sum() > 0:
                future_events = events_df[future_mask]
                # Look 500ms ahead
                future_500ms = future_events[future_events['timestamp'] <= t + 0.5]
                if len(future_500ms) > 0:
                    current_mid = events_df[events_df['timestamp'] <= t].iloc[-1]['midprice']
                    future_mid = future_500ms.iloc[-1]['midprice']
                    feats['future_midprice_change'] = future_mid - current_mid
                else:
                    feats['future_midprice_change'] = 0.0
            else:
                feats['future_midprice_change'] = 0.0
            
            results.append(feats)
        
        if verbose:
            print(f"  Done! Computed features at {len(results)} time points.")
        
        return pd.DataFrame(results)


def demo_feature_computation():
    """Quick demo showing how features work on synthetic data."""
    from synthetic_data import generate_dataset
    
    print("=" * 60)
    print("FEATURE ENGINEERING DEMO")
    print("=" * 60)
    
    # Generate data
    df = generate_dataset(n_events=10000, n_spoof_episodes=20, seed=42)
    
    # Create feature engine
    engine = HawkesFeatureEngine(
        betas=[1.0, 5.0, 20.0],
        gamma=0.5,
        lookback_seconds=5.0
    )
    
    print(f"\nFeature names ({len(engine.feature_names)}):")
    for name in engine.feature_names:
        print(f"  - {name}")
    
    # Compute features
    print("\nComputing features...")
    features_df = engine.compute_features_batch(df, sample_every_n=20)
    
    print(f"\nFeature matrix shape: {features_df.shape}")
    print(f"Spoof-nearby samples: {features_df['is_spoof_nearby'].sum()}")
    print(f"Normal samples: {(~features_df['is_spoof_nearby'].astype(bool)).sum()}")
    
    # Compare features during spoofing vs normal
    print("\n--- Feature comparison: SPOOF vs NORMAL ---")
    spoof_feats = features_df[features_df['is_spoof_nearby'] == 1]
    normal_feats = features_df[features_df['is_spoof_nearby'] == 0]
    
    key_features = [
        'size_anomaly_score', 
        'large_order_asymmetry', 
        'order_flow_imbalance',
        'cancel_imbalance',
        'cancel_to_place_ratio_bid',
        'cancel_to_place_ratio_ask',
    ]
    
    for feat in key_features:
        spoof_mean = spoof_feats[feat].mean()
        normal_mean = normal_feats[feat].mean()
        ratio = spoof_mean / normal_mean if normal_mean != 0 else float('inf')
        print(f"  {feat:35s}  Normal={normal_mean:.4f}  Spoof={spoof_mean:.4f}  Ratio={ratio:.2f}x")
    
    return features_df


if __name__ == "__main__":
    demo_feature_computation()
