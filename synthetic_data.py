"""
SYNTHETIC ORDER BOOK DATA GENERATOR
====================================
Generates realistic limit order book event data with injected spoofing episodes.
This lets you test and validate the detection framework before plugging in real data.

Event types:
  1 = Limit order placement (new order added to book)
  2 = Cancellation (order removed from book)
  3 = Market order / trade (aggressive order that crosses the spread)

Side:
  1 = Bid (buy side)
 -1 = Ask (sell side)
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class SpoofingEpisode:
    """Defines a spoofing episode to inject into the data."""
    start_time: float          # When spoof starts (seconds from midnight)
    fake_side: int             # 1=fake bid (wants to buy cheap), -1=fake ask (wants to sell high)
    fake_size: int             # Size of the fake order
    fake_distance_ticks: int   # Distance from best price in ticks
    real_size: int             # Size of the real order on opposite side
    cancel_delay_ms: float     # How long before fake is cancelled (milliseconds)
    

def generate_normal_order_flow(
    n_events: int = 50000,
    tick_size: float = 0.01,
    initial_midprice: float = 100.0,
    base_spread_ticks: int = 2,
    avg_order_size: int = 200,
    start_time: float = 34200.0,  # 9:30 AM in seconds
    seed: int = 42
) -> pd.DataFrame:
    """
    Generate realistic order flow with Hawkes-like clustering.
    
    Returns DataFrame with columns:
        timestamp, event_type, side, price, size, order_id, 
        best_bid, best_ask, midprice, distance_from_best_ticks
    """
    rng = np.random.RandomState(seed)
    
    # Hawkes process parameters for inter-arrival times
    mu = 50.0       # baseline event rate (events/sec)
    alpha = 30.0    # self-excitation
    beta = 50.0     # decay rate
    
    events = []
    t = start_time
    midprice = initial_midprice
    best_bid = midprice - (base_spread_ticks / 2) * tick_size
    best_ask = midprice + (base_spread_ticks / 2) * tick_size
    
    intensity = mu
    order_id_counter = 0
    active_orders = {}  # order_id -> (side, price, size, time)
    
    for i in range(n_events):
        # Hawkes-driven inter-arrival time (thinning algorithm simplified)
        dt = rng.exponential(1.0 / max(intensity, 1.0))
        t += dt
        
        # Decay intensity
        intensity = mu + (intensity - mu) * np.exp(-beta * dt) + alpha
        
        # Determine event type (weighted by market conditions)
        event_probs = [0.45, 0.30, 0.25]  # limit, cancel, market
        event_type = rng.choice([1, 2, 3], p=event_probs)
        
        # Determine side
        side = rng.choice([1, -1])
        
        # Determine size (log-normal for realistic heavy tails)
        size = int(np.exp(rng.normal(np.log(avg_order_size), 0.8)))
        size = max(100, min(size, 5000))  # clip to reasonable range
        
        # Determine distance from best price
        if event_type == 1:  # Limit order
            distance_ticks = rng.geometric(0.3)  # Most orders near best
            distance_ticks = min(distance_ticks, 20)
        elif event_type == 3:  # Market order
            distance_ticks = 0  # Crosses at best
        else:  # Cancellation
            distance_ticks = rng.geometric(0.25)
            distance_ticks = min(distance_ticks, 15)
        
        # Calculate price
        if side == 1:  # Bid
            price = best_bid - distance_ticks * tick_size
        else:  # Ask
            price = best_ask + distance_ticks * tick_size
        
        # Price impact from market orders
        if event_type == 3:
            impact = tick_size * (size / 1000) * 0.3 * rng.uniform(0.5, 1.5)
            if side == 1:  # Buy market order pushes price up
                midprice += impact
            else:
                midprice -= impact
            best_bid = round(midprice - (base_spread_ticks / 2) * tick_size, 2)
            best_ask = round(midprice + (base_spread_ticks / 2) * tick_size, 2)
        
        # Random walk component for midprice
        midprice += tick_size * rng.choice([-1, 0, 0, 0, 1])
        best_bid = round(midprice - (base_spread_ticks / 2) * tick_size, 2)
        best_ask = round(midprice + (base_spread_ticks / 2) * tick_size, 2)
        
        order_id_counter += 1
        
        events.append({
            'timestamp': t,
            'event_type': event_type,
            'side': side,
            'price': round(price, 2),
            'size': size,
            'order_id': order_id_counter,
            'best_bid': best_bid,
            'best_ask': best_ask,
            'midprice': round(midprice, 4),
            'distance_from_best_ticks': distance_ticks,
            'is_spoof': False,
            'spoof_episode_id': -1
        })
    
    return pd.DataFrame(events)


def inject_spoofing_episodes(
    df: pd.DataFrame,
    n_episodes: int = 50,
    tick_size: float = 0.01,
    seed: int = 123
) -> pd.DataFrame:
    """
    Inject spoofing episodes into normal order flow.
    
    A spoofing episode consists of:
    1. A large fake limit order placed on one side
    2. A small real market order on the opposite side (slightly after)
    3. Cancellation of the fake order (shortly after)
    
    Returns the augmented DataFrame with is_spoof and spoof_episode_id columns.
    """
    rng = np.random.RandomState(seed)
    
    all_events = df.to_dict('records')
    max_order_id = df['order_id'].max()
    
    # Pick random times for spoofing episodes
    time_range = df['timestamp'].max() - df['timestamp'].min()
    spoof_times = df['timestamp'].min() + rng.uniform(0.1, 0.9, n_episodes) * time_range
    spoof_times.sort()
    
    spoof_events = []
    
    for ep_id, spoof_time in enumerate(spoof_times):
        # Find the market state at this time
        mask = df['timestamp'] <= spoof_time
        if mask.sum() == 0:
            continue
        
        state = df[mask].iloc[-1]
        best_bid = state['best_bid']
        best_ask = state['best_ask']
        midprice = state['midprice']
        
        # Spoofer parameters (randomized for variety)
        fake_side = rng.choice([1, -1])
        fake_size = rng.choice([3000, 5000, 8000, 10000, 15000])
        fake_distance = rng.choice([2, 3, 4, 5])
        real_size = rng.choice([100, 200, 300, 500])
        cancel_delay = rng.uniform(0.05, 0.5)  # 50ms to 500ms
        
        max_order_id += 1
        fake_order_id = max_order_id
        
        # 1. FAKE order placement
        if fake_side == 1:  # Fake bid
            fake_price = best_bid - fake_distance * tick_size
        else:  # Fake ask
            fake_price = best_ask + fake_distance * tick_size
        
        spoof_events.append({
            'timestamp': spoof_time,
            'event_type': 1,  # Limit order
            'side': fake_side,
            'price': round(fake_price, 2),
            'size': fake_size,
            'order_id': fake_order_id,
            'best_bid': best_bid,
            'best_ask': best_ask,
            'midprice': midprice,
            'distance_from_best_ticks': fake_distance,
            'is_spoof': True,
            'spoof_episode_id': ep_id
        })
        
        # 2. REAL order on opposite side (10-50ms later)
        real_delay = rng.uniform(0.01, 0.05)
        max_order_id += 1
        
        spoof_events.append({
            'timestamp': spoof_time + real_delay,
            'event_type': 3,  # Market order (aggressive)
            'side': -fake_side,  # OPPOSITE side
            'price': best_ask if fake_side == 1 else best_bid,
            'size': real_size,
            'order_id': max_order_id,
            'best_bid': best_bid,
            'best_ask': best_ask,
            'midprice': midprice,
            'distance_from_best_ticks': 0,
            'is_spoof': True,
            'spoof_episode_id': ep_id
        })
        
        # 3. CANCEL the fake order
        spoof_events.append({
            'timestamp': spoof_time + cancel_delay,
            'event_type': 2,  # Cancellation
            'side': fake_side,
            'price': round(fake_price, 2),
            'size': fake_size,
            'order_id': fake_order_id,
            'best_bid': best_bid,
            'best_ask': best_ask,
            'midprice': midprice,
            'distance_from_best_ticks': fake_distance,
            'is_spoof': True,
            'spoof_episode_id': ep_id
        })
    
    # Combine and sort
    spoof_df = pd.DataFrame(spoof_events)
    combined = pd.concat([df, spoof_df], ignore_index=True)
    combined = combined.sort_values('timestamp').reset_index(drop=True)
    
    return combined


def generate_dataset(
    n_events: int = 50000,
    n_spoof_episodes: int = 50,
    seed: int = 42
) -> pd.DataFrame:
    """Convenience function: generate normal flow + inject spoofing."""
    print(f"Generating {n_events} normal events...")
    df = generate_normal_order_flow(n_events=n_events, seed=seed)
    print(f"Injecting {n_spoof_episodes} spoofing episodes...")
    df = inject_spoofing_episodes(df, n_episodes=n_spoof_episodes, seed=seed+1)
    
    n_spoof = df['is_spoof'].sum()
    print(f"Dataset: {len(df)} total events, {n_spoof} spoofing-related events")
    print(f"  Spoof episodes: {df[df['is_spoof']]['spoof_episode_id'].nunique()}")
    print(f"  Time range: {df['timestamp'].min():.1f}s - {df['timestamp'].max():.1f}s")
    
    return df


if __name__ == "__main__":
    df = generate_dataset()
    print("\nSample events:")
    print(df.head(10).to_string())
    print("\nSample spoofing events:")
    print(df[df['is_spoof']].head(9).to_string())
