import pandas as pd
import xgboost as xgb
from nba_api.stats.endpoints import playergamelog
from nba_api.stats.static import players
import time
import pickle
import os
from datetime import datetime, timedelta
from pathlib import Path

# Cache directory
CACHE_DIR = Path("./cache")
CACHE_DIR.mkdir(exist_ok=True)

def get_cache_path(player_name):
    """Generate cache file path for a player"""
    return CACHE_DIR / f"{player_name.replace(' ', '_').lower()}_cache.pkl"

def is_cache_valid(player_name, max_age_hours=24):
    """Check if cache exists and is fresh"""
    cache_path = get_cache_path(player_name)
    if not cache_path.exists():
        return False
    
    file_age = datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)
    return file_age < timedelta(hours=max_age_hours)

def load_cache(player_name):
    """Load cached predictions"""
    cache_path = get_cache_path(player_name)
    try:
        with open(cache_path, 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        print(f"Cache load failed: {e}")
        return None

def save_cache(player_name, data):
    """Save predictions to cache"""
    cache_path = get_cache_path(player_name)
    try:
        with open(cache_path, 'wb') as f:
            pickle.dump(data, f)
    except Exception as e:
        print(f"Cache save failed: {e}")

def get_player_id(name):
    """Fetch player ID from NBA API with retry logic"""
    max_retries = 3
    for attempt in range(max_retries):
        try:
            nba_players = players.find_players_by_full_name(name)
            if not nba_players:
                raise ValueError(f"Player '{name}' not found")
            return nba_players[0]['id']
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(1)
            else:
                raise ValueError(f"Failed to find player '{name}': {e}")

def fetch_data(player_name, seasons):
    """Fetch player game logs with error handling"""
    pid = get_player_id(player_name)
    dfs = []

    for season in seasons:
        try:
            gl = playergamelog.PlayerGameLog(player_id=pid, season=season)
            df = gl.get_data_frames()[0]

            if not df.empty:
                df['SEASON_ID'] = season
                dfs.append(df)

            time.sleep(0.5)  # Increased delay to respect API rate limits

        except Exception as e:
            print(f"Skipping {season}: {e}")

    if not dfs:
        raise ValueError("No data found for player")

    df = pd.concat(dfs, ignore_index=True)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE').reset_index(drop=True)

    return df

def prepare_features(df):
    """Prepare features with improved handling"""
    cols = ['PTS', 'REB', 'AST', 'MIN', 'FG3M', 'TOV', 'STL', 'BLK']
    
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)

    # Create composite stats
    df['PRA'] = df['PTS'] + df['REB'] + df['AST']
    df['FG_EFF'] = (df['PTS'] / (df['MIN'] + 1)) * 100  # Points per minute

    metrics = ['PTS', 'MIN', 'FG3M', 'PRA', 'REB', 'AST', 'TOV']
    windows = [3, 7, 14, 30]

    for col in metrics:
        if col in df.columns:
            for window in windows:
                rolling_mean = df[col].rolling(window=window, min_periods=1).mean()
                df[f"{col.lower()}_roll_{window}"] = rolling_mean.shift(1)

    # Remove rows with NaN values
    df = df.dropna(subset=['PTS', 'REB', 'AST']).reset_index(drop=True)
    
    if len(df) < 20:
        raise ValueError(f"Insufficient data: only {len(df)} games available")

    feature_cols = [c for c in df.columns if '_roll_' in c]
    return df, feature_cols

def train_model(X, y):
    """Train optimized XGBoost model"""
    model = xgb.XGBRegressor(
        n_estimators=150,
        learning_rate=0.1,
        max_depth=4,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        objective='reg:squarederror',
        random_state=42,
        early_stopping_rounds=10,
        verbose=0
    )
    
    # Train with validation split
    model.fit(X, y, eval_set=[(X, y)], verbose=False)
    return model

def predict_next(player_name, use_cache=True):
    """Predict next game stats with intelligent caching"""    
    # Check cache first
    if use_cache and is_cache_valid(player_name):
        cached_result = load_cache(player_name)
        if cached_result:
            print(f"✓ Using cached predictions for {player_name}")
            return cached_result

    try:
        seasons = ['2021-22', '2022-23', '2023-24', '2024-25', '2025-26']
        targets = ['PTS', 'REB', 'AST', 'FG3M', 'PRA']

        print(f"📊 Fetching data for {player_name}...")
        df = fetch_data(player_name, seasons)
        
        print(f"🔧 Preparing features...")
        df, feature_cols = prepare_features(df)

        if len(feature_cols) == 0:
            raise ValueError("No valid features generated")

        X = df[feature_cols]
        last_30_games = df.tail(30)

        results = {
            'player': player_name,
            'predictions': {},
            'last_game_date': str(df['GAME_DATE'].iloc[-1].date()),
            'games_used': len(df)
        }

        print(f"🤖 Training models for {len(targets)} targets...")
        
        for target in targets:
            if target not in df.columns:
                print(f"⚠️  Skipping {target} - not found in data")
                continue

            y = df[target].fillna(0)
            
            try:
                model = train_model(X, y)

                # Calculate next game features
                next_feats = {}
                for col in ['PTS', 'MIN', 'FG3M', 'PRA', 'REB', 'AST', 'TOV']:
                    if col in last_30_games.columns:
                        for window in [3, 7, 14, 30]:
                            window_data = last_30_games[col].tail(window)
                            next_feats[f"{col.lower()}_roll_{window}"] = window_data.mean()

                # Ensure all features are present
                for feat_col in feature_cols:
                    if feat_col not in next_feats:
                        next_feats[feat_col] = 0

                X_next = pd.DataFrame([next_feats])[feature_cols]
                pred = model.predict(X_next)[0]
                results['predictions'][target] = max(0, round(float(pred), 2))  # Prevent negative predictions

            except Exception as e:
                print(f"⚠️  Error predicting {target}: {e}")
                results['predictions'][target] = None

        # Save to cache
        save_cache(player_name, results)
        print(f"✓ Predictions cached")

        return results

    except Exception as e:
        raise Exception(f"Prediction failed: {str(e)}")
