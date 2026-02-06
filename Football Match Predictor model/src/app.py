
import streamlit as st
import pandas as pd
import pickle
import xgboost as xgb
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Set Page Config
st.set_page_config(
    page_title="PL Dynamic Predictor",
    page_icon="⚽",
    layout="wide"
)

# Styling
st.markdown("""
<style>
    .main {
        background-color: #f5f5f5;
    }
    .stButton>button {
        width: 100%;
        background-color: #00ff85;
        color: #38003c;
        font-weight: bold;
    }
    h1 {
        color: #38003c;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_resources():
    scores = {}
    try:
        with open("models/predictor.pkl", "rb") as f:
            scores["predictor"] = pickle.load(f)
        with open("models/team_profiles.pkl", "rb") as f:
            scores["profiles"] = pickle.load(f)
        with open("models/features.pkl", "rb") as f:
            scores["features"] = pickle.load(f)
    except FileNotFoundError:
        st.error("Models not found. Please run 'python src/model.py' first.")
        return None
    return scores

@st.cache_data
def load_data():
    if os.path.exists("data/matches.csv"):
        df = pd.read_csv("data/matches.csv")
        df['Date'] = pd.to_datetime(df['Date'])
        return df
    return None

def get_recent_stats(df, team_name, n=5):
    """
    Calculates the 'Current Form' (Average of last n games).
    """
    team_games = df[df['Team'] == team_name].sort_values("Date")
    if len(team_games) == 0:
        return None, 0
    
    last_n = team_games.tail(n)
    
    stats = {}
    cols = ['xG', 'xGA', 'Poss', 'Sh', 'SoT', 'GF', 'GA']
    
    for c in cols:
        if c in last_n.columns:
            val = pd.to_numeric(last_n[c], errors='coerce').mean()
            stats[f"Rolling_{c}_{n}"] = val
        else:
            stats[f"Rolling_{c}_{n}"] = 0.0
            
    return stats, len(team_games)

def main():
    st.title("⚽ Premier League Match Predictor")
    st.markdown("**Powered by Dynamic Feature Selection**")
    
    resources = load_resources()
    raw_df = load_data()
    
    if not resources or raw_df is None:
        st.stop()
        
    model = resources["predictor"]
    profiles = resources["profiles"]
    feature_cols = resources["features"]
    
    # Sidebar
    st.sidebar.header("Match Setup")
    teams = sorted(raw_df['Team'].unique())
    
    home_team = st.sidebar.selectbox("Home Team", teams, index=teams.index("Arsenal") if "Arsenal" in teams else 0)
    away_team = st.sidebar.selectbox("Away Team", teams, index=teams.index("Liverpool") if "Liverpool" in teams else 1)
    
    if home_team == away_team:
        st.sidebar.error("Teams must be different.")
    
    if st.sidebar.button("Predict Match"):
        # 1. Calculate Stats
        home_stats, h_games = get_recent_stats(raw_df, home_team)
        away_stats, a_games = get_recent_stats(raw_df, away_team)
        
        if h_games < 5 or a_games < 5:
            st.warning("Not enough data for one of the teams (need 5 games).")
        else:
            # Prepare Input Vector
            input_data = {}
            input_data['IsHome'] = 1
            
            # Map Home Stats
            for k, v in home_stats.items():
                input_data[k] = v
                
            # Map Away Stats
            for k, v in away_stats.items():
                input_data[f"Opp_{k}"] = v
            
            # Ensure all features present
            vector = []
            for col in feature_cols:
                vector.append(input_data.get(col, 0.0))
            
            # Predict
            probs = model.predict_proba([vector])[0]
            
            # Display
            col1, col2, col3 = st.columns(3)
            
            # Assuming 0=Loss (Away Win), 1=Draw, 2=Win (Home Win)
            # Verify: In data_collection, Result_Clean='L' -> 0. Loss for HOME team means AWAY Win.
            
            home_prob = probs[2]
            draw_prob = probs[1]
            away_prob = probs[0]
            
            with col1:
                st.metric(f"{home_team} Win", f"{home_prob:.1%}")
            with col2:
                st.metric("Draw", f"{draw_prob:.1%}")
            with col3:
                st.metric(f"{away_team} Win", f"{away_prob:.1%}")
                
            # Formatting Prediction
            if home_prob > away_prob and home_prob > draw_prob:
                winner = home_team
                confidence = home_prob
            elif away_prob > home_prob and away_prob > draw_prob:
                winner = away_team
                confidence = away_prob
            else:
                winner = "Draw"
                confidence = draw_prob
                
            st.success(f"**Prediction: {winner}** ({confidence:.1%} confidence)")
            
            # 3. Dynamic "Why" Section
            st.markdown("---")
            st.subheader("📊 Tactical Analysis (Why?)")
            
            c1, c2 = st.columns(2)
            
            with c1:
                st.markdown(f"**Key Factors for {home_team}**")
                if home_team in profiles:
                    top_feats = profiles[home_team]['top_features']
                    weights = profiles[home_team]['weights']
                    
                    # Display their current values for these top features
                    for feat, weight in zip(top_feats, weights):
                        val = input_data.get(feat, 0)
                        # Clean name
                        name = feat.replace("Rolling_", "").replace("_5", "")
                        st.progress(min(val/3.0 if 'xG' in name else val/100 if 'Poss' in name else val/20, 1.0)) # Rough scaling
                        st.caption(f"{name}: {val:.2f} (Importance: {weight:.2f})")
                else:
                    st.write("Profile not available.")

            with c2:
                st.markdown(f"**Key Factors for {away_team}**")
                if away_team in profiles:
                    top_feats = profiles[away_team]['top_features']
                    weights = profiles[away_team]['weights']
                    
                    for feat, weight in zip(top_feats, weights):
                        # For away team, "their" stats are mapped to Opp_ in the model, 
                        # BUT in the profile, they are stored as "Rolling_..."
                        # We have their raw inputs in `away_stats` dict
                        val = away_stats.get(feat, 0)
                        name = feat.replace("Rolling_", "").replace("_5", "")
                        st.progress(min(val/3.0 if 'xG' in name else val/100 if 'Poss' in name else val/20, 1.0))
                        st.caption(f"{name}: {val:.2f} (Importance: {weight:.2f})")
                else:
                    st.write("Profile not available.")

if __name__ == "__main__":
    main()
