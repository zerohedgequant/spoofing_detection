"""
REAL DATA ADAPTERS
===================
Connects the spoofing detection framework to actual market data sources.
All sources listed here have FREE tiers or are completely free.

QUICK START:
  Option A: Lobster Data (free academic data, best for learning)
  Option B: Databento (free tier, 1 day of real data)  
  Option C: Interactive Brokers API (free L2 with funded account)
  Option D: Polygon.io (free tier, delayed data)
  Option E: Manual CSV (if you have data from any source)

Usage:
  from real_data import load_lobster, load_csv, load_databento
  events_df = load_lobster("AAPL_2024-01-15")
  # Then plug into the framework:
  from features import HawkesFeatureEngine
  from model import PriceDistributionModel, SpoofingDetector
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional


# ═══════════════════════════════════════════════════════════════════
# OPTION A: LOBSTER DATA (FREE, BEST FOR LEARNING)
# ═══════════════════════════════════════════════════════════════════
# 
# HOW TO GET IT:
#   1. Go to https://lobsterdata.com/info/DataSamples.php
#   2. Download the free sample data (AAPL, AMZN, GOOG, INTC, MSFT)
#   3. You get two files per stock per day:
#      - {TICKER}_{DATE}_message.csv  (events)
#      - {TICKER}_{DATE}_orderbook.csv (book snapshots)
#
# LOBSTER MESSAGE FORMAT:
#   Column 1: Timestamp (seconds since midnight, to nanosecond)
#   Column 2: Event Type (1=add, 2=cancel, 3=delete, 4=execute_visible, 
#             5=execute_hidden, 7=trading_halt)
#   Column 3: Order ID
#   Column 4: Size
#   Column 5: Price (in dollar price × 10000, so $150.25 = 1502500)
#   Column 6: Direction (1=buy, -1=sell)
#
def load_lobster(
    message_file: str,
    orderbook_file: Optional[str] = None,
    tick_size: float = 0.01,
    max_events: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load LOBSTER format data into the framework's event format.
    
    Parameters
    ----------
    message_file : str
        Path to the _message.csv file
    orderbook_file : str, optional
        Path to the _orderbook.csv file (for best bid/ask).
        If not provided, best prices are estimated from events.
    tick_size : float
        Tick size for the instrument (default $0.01 for equities)
    max_events : int, optional
        Limit number of events (for testing)
    
    Returns
    -------
    pd.DataFrame ready for the spoofing detection framework
    
    Example
    -------
    >>> df = load_lobster(
    ...     "AAPL_2024-01-15_34200000_57600000_message_5.csv",
    ...     "AAPL_2024-01-15_34200000_57600000_orderbook_5.csv"
    ... )
    """
    print(f"Loading LOBSTER data from {message_file}...")
    
    # Load messages
    msg_cols = ['timestamp', 'event_type', 'order_id', 'size', 'price', 'direction']
    messages = pd.read_csv(message_file, header=None, names=msg_cols)
    
    if max_events:
        messages = messages.head(max_events)
    
    # Convert price from LOBSTER format (price × 10000) to dollars
    messages['price'] = messages['price'] / 10000.0
    
    # Map LOBSTER event types to our format
    # LOBSTER: 1=add, 2=partial_cancel, 3=full_cancel, 4=execute_visible, 5=execute_hidden
    # Ours:    1=limit_order, 2=cancel, 3=market_order/trade
    event_map = {
        1: 1,   # add → limit order
        2: 2,   # partial cancel → cancel
        3: 2,   # full cancel → cancel
        4: 3,   # execution (visible) → trade
        5: 3,   # execution (hidden) → trade
        7: None # trading halt → skip
    }
    messages['event_type_mapped'] = messages['event_type'].map(event_map)
    messages = messages.dropna(subset=['event_type_mapped'])
    messages['event_type_mapped'] = messages['event_type_mapped'].astype(int)
    
    # Load order book for best bid/ask (if available)
    if orderbook_file and Path(orderbook_file).exists():
        print(f"Loading order book from {orderbook_file}...")
        # LOBSTER orderbook: ask_price_1, ask_size_1, bid_price_1, bid_size_1, ...
        ob = pd.read_csv(orderbook_file, header=None)
        # Columns: 0=ask_p1, 1=ask_s1, 2=bid_p1, 3=bid_s1, 4=ask_p2, ...
        best_ask = ob.iloc[:, 0] / 10000.0
        best_bid = ob.iloc[:, 2] / 10000.0
        
        # Align with messages (same row count)
        if len(best_ask) == len(messages):
            messages['best_ask'] = best_ask.values
            messages['best_bid'] = best_bid.values
        else:
            # Truncate to match
            n = min(len(best_ask), len(messages))
            messages = messages.head(n)
            messages['best_ask'] = best_ask.values[:n]
            messages['best_bid'] = best_bid.values[:n]
    else:
        # Estimate best bid/ask from price stream
        print("No orderbook file — estimating best bid/ask from events...")
        messages['best_bid'] = messages['price'].rolling(100, min_periods=1).apply(
            lambda x: np.percentile(x[x < np.median(x)], 90) if len(x[x < np.median(x)]) > 0 else np.median(x)
        )
        messages['best_ask'] = messages['price'].rolling(100, min_periods=1).apply(
            lambda x: np.percentile(x[x > np.median(x)], 10) if len(x[x > np.median(x)]) > 0 else np.median(x)
        )
    
    messages['midprice'] = (messages['best_bid'] + messages['best_ask']) / 2.0
    
    # Calculate distance from best price in ticks
    messages['distance_from_best_ticks'] = np.where(
        messages['direction'] == 1,  # Buy side
        np.round((messages['best_bid'] - messages['price']) / tick_size).clip(0),
        np.round((messages['price'] - messages['best_ask']) / tick_size).clip(0)
    ).astype(int)
    
    # Build output DataFrame
    result = pd.DataFrame({
        'timestamp': messages['timestamp'].values,
        'event_type': messages['event_type_mapped'].values,
        'side': messages['direction'].values,
        'price': messages['price'].values,
        'size': messages['size'].values,
        'order_id': messages['order_id'].values,
        'best_bid': messages['best_bid'].values,
        'best_ask': messages['best_ask'].values,
        'midprice': messages['midprice'].values,
        'distance_from_best_ticks': messages['distance_from_best_ticks'].values,
        'is_spoof': False,          # Unknown for real data
        'spoof_episode_id': -1,
    })
    
    print(f"Loaded {len(result)} events")
    print(f"  Time range: {result['timestamp'].min():.1f}s - {result['timestamp'].max():.1f}s")
    print(f"  Price range: ${result['price'].min():.2f} - ${result['price'].max():.2f}")
    print(f"  Midprice: ${result['midprice'].median():.2f}")
    print(f"  Event types: {dict(result['event_type'].value_counts())}")
    
    return result


# ═══════════════════════════════════════════════════════════════════
# OPTION B: GENERIC CSV LOADER
# ═══════════════════════════════════════════════════════════════════
#
# If you have data from ANY source, format it as a CSV with these columns:
#   timestamp, event_type, side, price, size, order_id, best_bid, best_ask
#
def load_csv(
    filepath: str,
    tick_size: float = 0.01,
    timestamp_col: str = 'timestamp',
    event_type_col: str = 'event_type',
    side_col: str = 'side',
    price_col: str = 'price',
    size_col: str = 'size',
    order_id_col: str = 'order_id',
    best_bid_col: Optional[str] = 'best_bid',
    best_ask_col: Optional[str] = 'best_ask',
) -> pd.DataFrame:
    """
    Load any CSV file into the framework format.
    Handles various column naming conventions.
    
    Example
    -------
    >>> df = load_csv("my_data.csv", tick_size=0.25)  # for futures
    """
    print(f"Loading CSV from {filepath}...")
    raw = pd.read_csv(filepath)
    
    # Map columns
    result = pd.DataFrame()
    result['timestamp'] = raw[timestamp_col]
    result['event_type'] = raw[event_type_col]
    result['side'] = raw[side_col]
    result['price'] = raw[price_col]
    result['size'] = raw[size_col]
    result['order_id'] = raw[order_id_col] if order_id_col in raw.columns else range(len(raw))
    
    if best_bid_col and best_bid_col in raw.columns:
        result['best_bid'] = raw[best_bid_col]
        result['best_ask'] = raw[best_ask_col]
    else:
        # Estimate from price
        result['best_bid'] = result['price'].rolling(50, min_periods=1).quantile(0.4)
        result['best_ask'] = result['price'].rolling(50, min_periods=1).quantile(0.6)
    
    result['midprice'] = (result['best_bid'] + result['best_ask']) / 2.0
    
    result['distance_from_best_ticks'] = np.where(
        result['side'] == 1,
        np.round((result['best_bid'] - result['price']) / tick_size).clip(0),
        np.round((result['price'] - result['best_ask']) / tick_size).clip(0)
    ).astype(int)
    
    result['is_spoof'] = False
    result['spoof_episode_id'] = -1
    
    print(f"Loaded {len(result)} events from CSV")
    return result


# ═══════════════════════════════════════════════════════════════════
# OPTION C: DATABENTO FREE TIER
# ═══════════════════════════════════════════════════════════════════
#
# HOW TO GET IT:
#   1. Go to https://databento.com and create a free account
#   2. You get $X in free credits (enough for a few days of data)
#   3. pip install databento
#   4. Use the loader below
#
def load_databento(
    filepath: str,
    tick_size: float = 0.01,
) -> pd.DataFrame:
    """
    Load Databento MBO (Market-By-Order) data.
    
    Databento exports data as CSV or DBN format. This handles CSV exports.
    
    HOW TO DOWNLOAD:
      import databento as db
      client = db.Historical("YOUR_API_KEY")  # free key from databento.com
      data = client.timeseries.get_range(
          dataset="XNAS.ITCH",          # NASDAQ
          symbols=["AAPL"],
          schema="mbo",                  # Market-by-order (full LOB)
          start="2024-01-15",
          end="2024-01-16",
      )
      data.to_csv("aapl_mbo.csv")
    
    Then load with:
      df = load_databento("aapl_mbo.csv")
    """
    print(f"Loading Databento data from {filepath}...")
    raw = pd.read_csv(filepath)
    
    # Databento MBO schema columns:
    # ts_event, action, side, price, size, order_id, flags, sequence, ...
    # action: A=add, C=cancel, M=modify, T=trade, F=fill
    
    action_map = {'A': 1, 'C': 2, 'M': 2, 'T': 3, 'F': 3}
    side_map = {'B': 1, 'A': -1, 'N': 0}
    
    if 'action' in raw.columns:
        result = pd.DataFrame()
        result['timestamp'] = pd.to_datetime(raw['ts_event']).astype(int) / 1e9  # nanoseconds to seconds
        result['event_type'] = raw['action'].map(action_map)
        result['side'] = raw['side'].map(side_map)
        result['price'] = raw['price'] / 1e9 if raw['price'].max() > 1e6 else raw['price']
        result['size'] = raw['size']
        result['order_id'] = raw['order_id'] if 'order_id' in raw.columns else range(len(raw))
        
        result = result.dropna(subset=['event_type', 'side'])
        result = result[result['side'] != 0]
        
        # Compute best bid/ask from the data
        result['best_bid'] = result['price'].expanding().apply(
            lambda x: x[x < np.median(x[-100:])].iloc[-1] if len(x) > 10 else np.median(x), raw=False
        ).ffill()
        result['best_ask'] = result['price'].expanding().apply(
            lambda x: x[x > np.median(x[-100:])].iloc[-1] if len(x) > 10 else np.median(x), raw=False
        ).ffill()
    else:
        # Fallback: treat as generic CSV
        return load_csv(filepath, tick_size=tick_size)
    
    result['midprice'] = (result['best_bid'] + result['best_ask']) / 2.0
    result['distance_from_best_ticks'] = np.where(
        result['side'] == 1,
        np.round((result['best_bid'] - result['price']) / tick_size).clip(0),
        np.round((result['price'] - result['best_ask']) / tick_size).clip(0)
    ).astype(int)
    result['is_spoof'] = False
    result['spoof_episode_id'] = -1
    
    print(f"Loaded {len(result)} events")
    return result


# ═══════════════════════════════════════════════════════════════════
# OPTION D: POLYGON.IO FREE TIER
# ═══════════════════════════════════════════════════════════════════
#
# HOW TO GET IT:
#   1. Go to https://polygon.io and create a free account
#   2. Free tier gives you delayed quotes and some historical data
#   3. pip install polygon-api-client
#   4. Note: Free tier has limited LOB depth (usually just L1/L2)
#      For full depth you need a paid plan
#
# This is more limited than Lobster/Databento for spoofing detection
# because the free tier doesn't give you full order-by-order data.
# But it's useful for getting familiar with the workflow.


# ═══════════════════════════════════════════════════════════════════
# OPTION E: INTERACTIVE BROKERS (FREE WITH FUNDED ACCOUNT)
# ═══════════════════════════════════════════════════════════════════
#
# If you have an IBKR account (even with minimum funding):
#   1. pip install ib_insync
#   2. Enable API access in TWS/Gateway settings
#   3. You get free L2 data for many exchanges
#
# Here's how to RECORD live L2 data for later analysis:
#
IBKR_RECORDER_CODE = """
# === IBKR Live L2 Recorder ===
# Run this during market hours to record order book events
# Then analyze offline with the spoofing framework

from ib_insync import *
import csv
import time
from datetime import datetime

# Connect to TWS or IB Gateway
ib = IB()
ib.connect('127.0.0.1', 7497, clientId=1)  # 7497=TWS paper, 4002=Gateway

# Define the contract
contract = Stock('AAPL', 'SMART', 'USD')
# For futures: contract = Future('ES', '202403', 'CME')

# Subscribe to L2 market data
ib.reqMktDepth(contract, numRows=10)  # Top 10 levels

# Open CSV for recording
filename = f"lob_record_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
csvfile = open(filename, 'w', newline='')
writer = csv.writer(csvfile)
writer.writerow(['timestamp', 'event_type', 'side', 'price', 'size', 
                  'order_id', 'best_bid', 'best_ask', 'position'])

event_counter = 0
best_bid = 0
best_ask = float('inf')

def on_depth_event(ticker, *args):
    global event_counter, best_bid, best_ask
    
    for dom_level in ticker.domBids:
        if dom_level.price > best_bid:
            best_bid = dom_level.price
    for dom_level in ticker.domAsks:
        if dom_level.price < best_ask:
            best_ask = dom_level.price
    
    # Record each update
    t = time.time()
    for level in ticker.domBids:
        event_counter += 1
        writer.writerow([t, 1, 1, level.price, level.size, 
                         event_counter, best_bid, best_ask, level.position])
    for level in ticker.domAsks:
        event_counter += 1
        writer.writerow([t, 1, -1, level.price, level.size,
                         event_counter, best_bid, best_ask, level.position])
    csvfile.flush()

# Run for N minutes
print(f"Recording L2 data to {filename}...")
print("Press Ctrl+C to stop")

try:
    ib.pendingTickersEvent += on_depth_event
    duration = 30 * 60  # 30 minutes
    ib.sleep(duration)
except KeyboardInterrupt:
    pass

csvfile.close()
ib.disconnect()
print(f"Saved {event_counter} events to {filename}")
"""


# ═══════════════════════════════════════════════════════════════════
# COMPLETE PIPELINE WITH REAL DATA
# ═══════════════════════════════════════════════════════════════════

def run_real_data_pipeline(
    events_df: pd.DataFrame,
    instrument_type: str = "equity_liquid",  # or "equity_midcap", "futures"
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run the full spoofing detection pipeline on real data.
    
    This is the function you call after loading data from any source.
    
    Parameters
    ----------
    events_df : pd.DataFrame
        Data from any of the loaders above
    instrument_type : str
        Controls parameter tuning:
        - "equity_liquid": AAPL, MSFT, SPY, etc.
        - "equity_midcap": Less liquid stocks
        - "futures": ES, NQ, CL, etc.
    
    Returns
    -------
    pd.DataFrame with detection results
    """
    from features import HawkesFeatureEngine
    from model import PriceDistributionModel, SpoofingDetector
    
    # ── Parameter presets per instrument type ──
    presets = {
        "equity_liquid": {
            "betas": [5.0, 20.0, 100.0],
            "gamma": 1.0,
            "lookback": 2.0,
            "tick_size": 0.01,
            "size_threshold_pct": 95.0,
        },
        "equity_midcap": {
            "betas": [1.0, 5.0, 20.0],
            "gamma": 0.5,
            "lookback": 5.0,
            "tick_size": 0.01,
            "size_threshold_pct": 93.0,
        },
        "futures": {
            "betas": [10.0, 50.0, 200.0],
            "gamma": 0.3,
            "lookback": 1.0,
            "tick_size": 0.25,
            "size_threshold_pct": 95.0,
        },
    }
    
    params = presets.get(instrument_type, presets["equity_liquid"])
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"  SPOOFING DETECTION - REAL DATA MODE")
        print(f"  Instrument type: {instrument_type}")
        print(f"  Parameters: {params}")
        print(f"{'='*60}")
    
    # Step 1: Features
    if verbose:
        print("\n[1/3] Computing features...")
    engine = HawkesFeatureEngine(
        betas=params["betas"],
        gamma=params["gamma"],
        lookback_seconds=params["lookback"],
    )
    features_df = engine.compute_features_batch(
        events_df, sample_every_n=10, verbose=verbose
    )
    
    # Step 2: Train model
    if verbose:
        print("\n[2/3] Training price distribution model...")
    model = PriceDistributionModel(
        hidden_layers=(64, 32, 16),
        learning_rate=0.001,
        max_iter=300,
    )
    model.fit(features_df, verbose=verbose)
    
    # Step 3: Detect
    if verbose:
        print("\n[3/3] Running detection...")
    detector = SpoofingDetector(
        model=model,
        feature_engine=engine,
        size_threshold_percentile=params["size_threshold_pct"],
        profit_threshold=0.0,
        tick_size=params["tick_size"],
    )
    results = detector.scan_for_spoofing(events_df, features_df, verbose=verbose)
    
    # Since we don't have labels for real data, focus on the suspicious ones
    if len(results) > 0:
        suspicious = results[results['is_suspicious']].sort_values(
            'expected_profit', ascending=False
        )
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"  TOP SUSPICIOUS EVENTS (review these manually)")
            print(f"{'='*60}")
            print(f"\nFound {len(suspicious)} suspicious events out of {len(results)} candidates\n")
            
            for i, (_, row) in enumerate(suspicious.head(15).iterrows()):
                side_str = "BID" if row['fake_side'] == 1 else "ASK"
                t = row['timestamp']
                time_str = f"{int(t//3600):02d}:{int((t%3600)//60):02d}:{t%60:05.2f}"
                print(f"  #{i+1:2d}  {time_str}  {side_str:3s}  "
                      f"size={row['size']:>7,.0f}  dist={row['fake_distance_ticks']:.0f}t  "
                      f"E[profit]={row['expected_profit']:>8.2f}  "
                      f"P(move)={row['p_favorable_move']:.1%}  "
                      f"P(fill)={row['p_fake_fill']:.1%}")
            
            print(f"\n  Review these timestamps in your order book viewer to confirm.")
            print(f"  Look for: quick cancellation (<500ms), opposite-side trade, size anomaly.")
    
    return results


# ═══════════════════════════════════════════════════════════════════
# EXAMPLE USAGE
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════╗
║         SPOOFING DETECTION - REAL DATA LAUNCHER             ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  Option A: LOBSTER DATA (recommended first step)             ║
║    1. Download from lobsterdata.com/info/DataSamples.php     ║
║    2. Run:                                                   ║
║       df = load_lobster("AAPL_message.csv", "AAPL_ob.csv")  ║
║       results = run_real_data_pipeline(df, "equity_liquid")  ║
║                                                              ║
║  Option B: YOUR OWN CSV                                      ║
║    df = load_csv("mydata.csv", tick_size=0.01)               ║
║    results = run_real_data_pipeline(df, "equity_liquid")     ║
║                                                              ║
║  Option C: SYNTHETIC (test the framework)                    ║
║    python main.py                                            ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    # Demo with synthetic data
    print("Running demo with synthetic data...\n")
    from synthetic_data import generate_dataset
    df = generate_dataset(n_events=20000, n_spoof_episodes=30)
    results = run_real_data_pipeline(df, instrument_type="equity_liquid")
