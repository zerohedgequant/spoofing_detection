"""
PRICE DISTRIBUTION MODEL
==========================
This module predicts the DISTRIBUTION of future price changes, not just
a point estimate. This is critical because the spoofing profit calculation
needs probabilities, not just expected values.

Architecture:
  Input (Hawkes features) → MLP → [μ, σ, ξ] (mean, std, skewness params)
  
The output parameterizes a "skew-normal-like" distribution, so we can answer:
  "Given current order flow, what is P(price drops > X in next T ms)?"

We use sklearn's MLPRegressor as the backbone since we don't have PyTorch/TF,
but the framework is designed so you can swap in a proper mixture density 
network when you have the dependencies.
"""

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, Optional
import warnings
warnings.filterwarnings('ignore')


class PriceDistributionModel:
    """
    Predicts the conditional distribution of future price changes.
    
    Two-head architecture (implemented via two separate MLPs):
      Head 1: Predicts E[ΔP] (expected price change)
      Head 2: Predicts Var[ΔP] (volatility of price change)
    
    Together these parameterize a Gaussian distribution for ΔP.
    
    For a production system, you'd replace this with a proper MDN
    (Mixture Density Network) using PyTorch/TF.
    
    Usage:
        model = PriceDistributionModel()
        model.fit(features_df)
        mu, sigma = model.predict_distribution(new_features)
        prob = model.probability_of_move(new_features, threshold=0.01)
    """
    
    def __init__(
        self,
        hidden_layers: Tuple[int, ...] = (64, 32, 16),
        learning_rate: float = 0.001,
        max_iter: int = 500,
        random_state: int = 42
    ):
        self.hidden_layers = hidden_layers
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.random_state = random_state
        
        # Two-head model
        self.mean_model = MLPRegressor(
            hidden_layer_sizes=hidden_layers,
            learning_rate_init=learning_rate,
            max_iter=max_iter,
            random_state=random_state,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            activation='relu',
        )
        
        self.variance_model = MLPRegressor(
            hidden_layer_sizes=hidden_layers,
            learning_rate_init=learning_rate,
            max_iter=max_iter,
            random_state=random_state + 1,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            activation='relu',
        )
        
        self.scaler_X = StandardScaler()
        self.scaler_y_mean = StandardScaler()
        
        self.feature_names = None
        self.is_fitted = False
        self.fit_metrics = {}
    
    def _get_feature_columns(self, df: pd.DataFrame):
        """Get feature column names (everything except metadata/targets)."""
        exclude = {'timestamp', 'is_spoof_nearby', 'future_midprice_change'}
        return [c for c in df.columns if c not in exclude]
    
    def fit(self, features_df: pd.DataFrame, verbose: bool = True) -> Dict:
        """
        Train the model on historical feature data.
        
        Parameters
        ----------
        features_df : pd.DataFrame
            Output from HawkesFeatureEngine.compute_features_batch()
            Must contain 'future_midprice_change' as target.
        
        Returns
        -------
        dict : Training metrics
        """
        self.feature_names = self._get_feature_columns(features_df)
        
        X = features_df[self.feature_names].values
        y_raw = features_df['future_midprice_change'].values
        
        # Remove NaN/inf
        valid = np.isfinite(X).all(axis=1) & np.isfinite(y_raw)
        X = X[valid]
        y_raw = y_raw[valid]
        
        if verbose:
            print(f"Training on {len(X)} samples with {len(self.feature_names)} features")
        
        # Scale features
        X_scaled = self.scaler_X.fit_transform(X)
        
        # Target 1: Expected price change (mean)
        y_mean = y_raw.copy()
        
        # Target 2: Squared residual (proxy for variance)
        # We'll train this after getting mean predictions
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_mean, test_size=0.2, random_state=self.random_state
        )
        
        # === HEAD 1: Mean prediction ===
        if verbose:
            print("Training mean prediction head...")
        self.mean_model.fit(X_train, y_train)
        
        train_preds = self.mean_model.predict(X_train)
        test_preds = self.mean_model.predict(X_test)
        
        train_rmse = np.sqrt(np.mean((train_preds - y_train) ** 2))
        test_rmse = np.sqrt(np.mean((test_preds - y_test) ** 2))
        
        if verbose:
            print(f"  Mean model - Train RMSE: {train_rmse:.6f}, Test RMSE: {test_rmse:.6f}")
        
        # === HEAD 2: Variance prediction ===
        # Target is the squared residual from the mean model
        all_mean_preds = self.mean_model.predict(X_scaled)
        y_variance = (y_raw - all_mean_preds) ** 2
        
        # Clip extreme variances
        y_variance = np.clip(y_variance, 0, np.percentile(y_variance, 99))
        
        X_train_v, X_test_v, y_train_v, y_test_v = train_test_split(
            X_scaled, y_variance, test_size=0.2, random_state=self.random_state
        )
        
        if verbose:
            print("Training variance prediction head...")
        self.variance_model.fit(X_train_v, y_train_v)
        
        self.is_fitted = True
        
        # Store metrics
        self.fit_metrics = {
            'n_samples': len(X),
            'n_features': len(self.feature_names),
            'mean_train_rmse': train_rmse,
            'mean_test_rmse': test_rmse,
            'mean_model_loss_curve': self.mean_model.loss_curve_,
        }
        
        if verbose:
            print(f"Model fitted successfully!")
            print(f"  Features: {len(self.feature_names)}")
            print(f"  Samples: {len(X)}")
        
        return self.fit_metrics
    
    def predict_distribution(
        self,
        features: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict the distribution parameters for new data.
        
        Parameters
        ----------
        features : array of shape (n_samples, n_features) or (n_features,)
        
        Returns
        -------
        mu : array - Expected price change
        sigma : array - Standard deviation of price change
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted yet. Call fit() first.")
        
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        X_scaled = self.scaler_X.transform(features)
        
        mu = self.mean_model.predict(X_scaled)
        variance = self.variance_model.predict(X_scaled)
        
        # Ensure positive variance
        variance = np.maximum(variance, 1e-10)
        sigma = np.sqrt(variance)
        
        return mu, sigma
    
    def probability_of_move(
        self,
        features: np.ndarray,
        threshold: float = 0.01,
        direction: str = 'down'
    ) -> np.ndarray:
        """
        P(price moves more than threshold in given direction).
        
        This is the key function for spoofing detection!
        
        Parameters
        ----------
        features : array
        threshold : float
            Price change threshold (e.g., 0.01 = 1 cent)
        direction : str
            'up' or 'down'
        
        Returns
        -------
        array of probabilities
        """
        from scipy.stats import norm
        
        mu, sigma = self.predict_distribution(features)
        
        if direction == 'down':
            # P(ΔP < -threshold)
            z = (-threshold - mu) / sigma
            prob = norm.cdf(z)
        else:
            # P(ΔP > threshold)
            z = (threshold - mu) / sigma
            prob = 1.0 - norm.cdf(z)
        
        return prob
    
    def predict_distribution_df(
        self,
        features_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Predict distribution and return as DataFrame with all info."""
        X = features_df[self.feature_names].values
        mu, sigma = self.predict_distribution(X)
        
        result = features_df.copy()
        result['pred_mu'] = mu
        result['pred_sigma'] = sigma
        
        return result


class SpoofingDetector:
    """
    The main detection engine. Uses the price distribution model to 
    evaluate whether each large order has positive expected spoofing profit.
    
    Detection Logic:
    ================
    For each candidate event (large limit order), compute:
    
    1. P(price moves in desired direction) - from the neural network
    2. Expected profit if real order fills
    3. P(fake order gets filled) - estimated from order book depth
    4. Expected loss if fake order fills
    5. Transaction costs
    
    Expected Spoofing Profit = (1) × (2) - (3) × (4) - (5)
    
    If positive → FLAG as suspicious
    
    Additional heuristics:
    - Size ratio: fake_size / typical_size (spoofers use unusually large orders)
    - Cancel speed: how fast was it cancelled? (spoofers cancel fast)
    - Placement pattern: distance from best price (spoofers use specific distances)
    """
    
    def __init__(
        self,
        model: PriceDistributionModel,
        feature_engine,
        size_threshold_percentile: float = 95.0,
        profit_threshold: float = 0.0,
        tick_size: float = 0.01,
    ):
        self.model = model
        self.feature_engine = feature_engine
        self.size_threshold_percentile = size_threshold_percentile
        self.profit_threshold = profit_threshold
        self.tick_size = tick_size
        
    def identify_candidate_events(
        self,
        events_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Find events that COULD be spoofing (large limit orders).
        
        A candidate event must be:
        1. A limit order (event_type == 1)
        2. Unusually large (above the size threshold)
        3. Not at the best price (distance > 0)
        """
        size_threshold = events_df['size'].quantile(
            self.size_threshold_percentile / 100
        )
        
        candidates = events_df[
            (events_df['event_type'] == 1) &          # Limit order
            (events_df['size'] >= size_threshold) &    # Large size
            (events_df['distance_from_best_ticks'] >= 1) &  # Not at best
            (events_df['distance_from_best_ticks'] <= 10)   # Not too far
        ].copy()
        
        return candidates
    
    def estimate_fill_probability(
        self,
        distance_ticks: int,
        size: int,
        side: int,
        avg_volume: float = 5000.0
    ) -> float:
        """
        Estimate probability that an order at given distance gets filled.
        
        Simple model: P(fill) decreases with distance and increases with 
        market activity relative to order size.
        
        In production, you'd use a more sophisticated model based on 
        actual historical fill rates at each price level.
        """
        # Base fill probability decays exponentially with distance
        base_p = np.exp(-0.5 * distance_ticks)
        
        # Adjust for size (larger orders harder to fill completely)
        size_factor = min(1.0, avg_volume / size)
        
        return base_p * size_factor * 0.3  # Scale factor
    
    def compute_spoofing_profit(
        self,
        features: np.ndarray,
        fake_size: int,
        fake_distance_ticks: int,
        fake_side: int,
        real_size: int = 200,
        horizon_seconds: float = 0.5,
    ) -> Dict:
        """
        Compute expected profit from a hypothetical spoofing strategy.
        
        Parameters
        ----------
        features : array
            Current market features
        fake_size : int
            Size of the (potentially fake) order
        fake_distance_ticks : int
            Distance from best price in ticks
        fake_side : int
            Side of fake order (1=bid, -1=ask)
        real_size : int
            Hypothetical real order size on opposite side
        horizon_seconds : float
            Time horizon for the price impact
        
        Returns
        -------
        dict with profit breakdown
        """
        # What direction does the spoofer want price to move?
        # If fake bid → wants to scare sellers → wants price DOWN → buys cheap
        # If fake ask → wants to scare buyers → wants price UP → sells high
        desired_direction = 'down' if fake_side == 1 else 'up'
        
        # 1. Probability that price moves in the desired direction
        price_threshold = self.tick_size * 1  # At least 1 tick
        p_move = float(self.model.probability_of_move(
            features, threshold=price_threshold, direction=desired_direction
        )[0])
        
        # 2. Expected profit if real order fills
        mu, sigma = self.model.predict_distribution(features)
        expected_move = abs(float(mu[0]))  
        profit_if_fills = real_size * max(expected_move, self.tick_size)
        
        # 3. Probability fake order gets filled (BAD for spoofer)
        p_fake_fill = self.estimate_fill_probability(
            fake_distance_ticks, fake_size, fake_side
        )
        
        # 4. Expected loss if fake fills
        loss_if_fake_fills = fake_size * fake_distance_ticks * self.tick_size
        
        # 5. Transaction costs
        transaction_costs = real_size * self.tick_size * 0.5
        
        # Expected spoofing profit
        expected_profit = (
            p_move * profit_if_fills
            - p_fake_fill * loss_if_fake_fills
            - transaction_costs
        )
        
        return {
            'expected_profit': expected_profit,
            'p_favorable_move': p_move,
            'profit_if_fills': profit_if_fills,
            'p_fake_fill': p_fake_fill,
            'loss_if_fake_fills': loss_if_fake_fills,
            'transaction_costs': transaction_costs,
            'is_suspicious': expected_profit > self.profit_threshold,
            'fake_size': fake_size,
            'fake_distance_ticks': fake_distance_ticks,
            'fake_side': fake_side,
        }
    
    def scan_for_spoofing(
        self,
        events_df: pd.DataFrame,
        features_df: pd.DataFrame,
        verbose: bool = True
    ) -> pd.DataFrame:
        """
        Scan all candidate events and flag suspicious ones.
        
        This is the main detection function. It:
        1. Identifies large limit orders
        2. For each one, computes the expected spoofing profit
        3. Flags orders where spoofing would be profitable
        
        Returns DataFrame of flagged events with spoofing analysis.
        """
        candidates = self.identify_candidate_events(events_df)
        
        if verbose:
            print(f"Found {len(candidates)} candidate events to analyze")
        
        results = []
        
        for idx, event in candidates.iterrows():
            t = event['timestamp']
            
            # Find closest feature computation time
            time_diffs = np.abs(features_df['timestamp'].values - t)
            closest_idx = np.argmin(time_diffs)
            
            if time_diffs[closest_idx] > 1.0:
                continue  # No features available near this time
            
            # Get features
            feat_row = features_df.iloc[closest_idx]
            feat_values = feat_row[self.model.feature_names].values.astype(float)
            
            # Compute spoofing profit
            profit_analysis = self.compute_spoofing_profit(
                features=feat_values,
                fake_size=int(event['size']),
                fake_distance_ticks=int(event['distance_from_best_ticks']),
                fake_side=int(event['side']),
            )
            
            # Add event metadata
            profit_analysis['timestamp'] = t
            profit_analysis['actual_is_spoof'] = event['is_spoof']
            profit_analysis['order_id'] = event['order_id']
            profit_analysis['size'] = event['size']
            profit_analysis['price'] = event['price']
            
            # Heuristic scores
            profit_analysis['size_anomaly'] = feat_row.get('size_anomaly_score', 1.0)
            profit_analysis['cancel_imbalance'] = feat_row.get('cancel_imbalance', 0.0)
            
            results.append(profit_analysis)
        
        results_df = pd.DataFrame(results)
        
        if verbose and len(results_df) > 0:
            n_flagged = results_df['is_suspicious'].sum()
            n_actual = results_df['actual_is_spoof'].sum()
            
            # Detection metrics
            true_pos = ((results_df['is_suspicious']) & (results_df['actual_is_spoof'])).sum()
            false_pos = ((results_df['is_suspicious']) & (~results_df['actual_is_spoof'])).sum()
            false_neg = ((~results_df['is_suspicious']) & (results_df['actual_is_spoof'])).sum()
            true_neg = ((~results_df['is_suspicious']) & (~results_df['actual_is_spoof'])).sum()
            
            precision = true_pos / (true_pos + false_pos) if (true_pos + false_pos) > 0 else 0
            recall = true_pos / (true_pos + false_neg) if (true_pos + false_neg) > 0 else 0
            
            print(f"\n{'='*50}")
            print(f"SPOOFING DETECTION RESULTS")
            print(f"{'='*50}")
            print(f"Candidates analyzed: {len(results_df)}")
            print(f"Flagged as suspicious: {n_flagged}")
            print(f"Actually spoofing: {n_actual}")
            print(f"True Positives: {true_pos}")
            print(f"False Positives: {false_pos}")
            print(f"False Negatives: {false_neg}")
            print(f"True Negatives: {true_neg}")
            print(f"Precision: {precision:.3f}")
            print(f"Recall: {recall:.3f}")
        
        return results_df
