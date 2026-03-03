"""
SPOOFING DETECTION FRAMEWORK - COMPLETE GUIDE
===============================================

A practical implementation of the Hawkes Process + Neural Network approach
to detecting order book spoofing in equity and futures markets.

ARCHITECTURE OVERVIEW
=====================

    ┌──────────────┐     ┌──────────────────┐     ┌───────────────────┐     ┌──────────────┐
    │  LOB Events  │ ──► │ Hawkes Features   │ ──► │ Price Dist. Model │ ──► │  Spoof Test  │
    │  (raw data)  │     │ (26 features)     │     │ (μ, σ of ΔP)     │     │  (E[profit]) │
    └──────────────┘     └──────────────────┘     └───────────────────┘     └──────────────┘

FILES
=====
  synthetic_data.py  - Generate test data with injected spoofing episodes
  features.py        - Hawkes-inspired feature engineering engine
  model.py           - Neural network + detection logic
  main.py            - Full pipeline runner

QUICK START
===========
    python3 main.py

DATA FORMAT
===========
If you have real market data, format it as a DataFrame with these columns:

    timestamp              float   - Seconds since midnight (or Unix epoch)
    event_type             int     - 1=limit order, 2=cancel, 3=market order/trade
    side                   int     - 1=bid (buy), -1=ask (sell)
    price                  float   - Order price
    size                   int     - Order size in shares/contracts
    order_id               int     - Unique order identifier
    best_bid               float   - Current best bid price
    best_ask               float   - Current best ask price
    midprice               float   - (best_bid + best_ask) / 2
    distance_from_best_ticks  int  - Distance from best price in tick sizes

For labeled data (training), also include:
    is_spoof               bool    - Whether this event is part of a spoofing episode

ADAPTING TO YOUR DATA
=====================

1. Replace generate_dataset() with your data loader
2. Tune parameters:
   - β values: [fast, medium, slow] decay rates 
     * Liquid stocks: [5, 20, 100]
     * Futures: [10, 50, 200]
     * Less liquid: [1, 5, 20]
   - γ (spatial decay): 0.3-1.0 (lower = more weight on distant orders)
   - lookback_seconds: 1-10 (shorter for faster markets)
3. Train on labeled data if available, otherwise use unsupervised anomaly detection

PARAMETER TUNING GUIDE
=======================

β (temporal decay):
  Think of 1/β as the "memory length" in seconds.
  β=1  → memory ~1 second (slow dynamics)
  β=5  → memory ~200ms (medium)
  β=20 → memory ~50ms (fast, microstructure)
  
  Using multiple β values captures activity at different timescales.
  Spoofing typically shows up strongly at fast timescales (β=20)
  but not at slow ones (β=1), because it's a short-lived event.

γ (spatial decay):
  Controls how much an order's distance from the best price reduces its weight.
  γ=0.3 → distant orders still matter (good for futures with deep books)
  γ=0.5 → moderate decay (good for liquid equities)
  γ=1.0 → only near-best orders matter (good for thin books)

UPGRADE PATH
=============
1. sklearn MLPRegressor → PyTorch Mixture Density Network
2. Add order-level features: time-to-cancel, modify count, iceberg detection
3. Add cross-asset features: are other correlated instruments being spoofed?
4. Ensemble with gradient boosted trees (XGBoost/LightGBM) for heuristic features
5. Add known spoofing pattern templates (ladder spoofing, layering)
"""

# This file serves as documentation. Run main.py for the full pipeline.
if __name__ == "__main__":
    print(__doc__)
