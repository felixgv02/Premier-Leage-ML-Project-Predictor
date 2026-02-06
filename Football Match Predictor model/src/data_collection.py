
import pandas as pd
import os

def load_local_data(filepath):
    """
    Loads the user-provided matches.csv file.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    return df

def process_data(df):
    """
    1. Cleans data (Date, Numeric columns)
    2. Calculates Rolling Averages (Last 5 Games) for Team
    3. Merges Opponent Rolling Averages onto the match row
    """
    print("Processing Data...")
    
    # Basic cleaning
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Map Result (L=0, D=1, W=2)
    result_map = {'L': 0, 'D': 1, 'W': 2}
    df['Target'] = df['Result'].map(result_map)
    
    # Encode Venue (Home=1, Away=0)
    df['IsHome'] = (df['Venue'] == 'Home').astype(int)

    # Numeric features for rolling averages
    feature_cols = ['xG', 'xGA', 'Poss', 'Sh', 'SoT', 'GF', 'GA']
    
    # Ensure they are numeric
    for col in feature_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Calculate rolling avg for features (Shift 1 to use past data only)
    rolling_cols = []
    for col in feature_cols:
        if col in df.columns:
            new_col = f"Rolling_{col}_5"
            rolling_cols.append(new_col)
            
            df[new_col] = df.groupby('Team')[col].transform(lambda x: x.shift(1).rolling(window=5).mean())

    # Drop early season games where we don't have enough history (first 5 games)
    df_clean = df.dropna(subset=rolling_cols).copy()
    
    print(f"Data shape after rolling cleaning: {df_clean.shape}")
    
    # Merge Opponent Stats
    # Create subset of rolling stats to merge based on Date and Opponent
    daily_team_stats = df_clean[['Date', 'Team'] + rolling_cols].copy()
    
    msg_cols = {col: f"Opp_{col}" for col in rolling_cols}
    daily_team_stats = daily_team_stats.rename(columns=msg_cols)
    daily_team_stats = daily_team_stats.rename(columns={'Team': 'Opponent'})
    
    final_df = df_clean.merge(daily_team_stats, on=['Date', 'Opponent'], how='inner')
    
    print(f"Data shape after opponent merge: {final_df.shape}")
    
    return final_df

if __name__ == "__main__":
    try:
        # Define paths
        base_dir = "data"
        input_file = f"{base_dir}/matches.csv"
        output_file = f"{base_dir}/processed_matches.csv"
        
        # Load
        df = load_local_data(input_file)
        
        # Process
        processed_df = process_data(df)
        
        # Save
        processed_df.to_csv(output_file, index=False)
        print(f"SUCCESS: Processed data saved to {output_file}")
        print("Columns:", processed_df.columns.tolist())
        
    except Exception as e:
        print(f"Error: {e}")
