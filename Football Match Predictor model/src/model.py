
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

class TeamProfiler:
    """
    Stage 1: Analyzes each team individually to find winning winning features.
    """
    def __init__(self):
        self.team_profiles = {}

    def train(self, df):
        print("Training Team Profiler (Stage 1)...")
        teams = df['Team'].unique()
        
        # Features to analyze
        feature_cols = [c for c in df.columns if "Rolling" in c or c == "IsHome"]
        
        for team in teams:
            team_df = df[df['Team'] == team].copy()
            
            if len(team_df) < 10:
                continue 
            
            X = team_df[feature_cols]
            y = team_df['Target']
            
            # Simple Random Forest to get feature correlation/importance
            rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
            rf.fit(X, y)
            
            # Get importances
            importances = pd.Series(rf.feature_importances_, index=feature_cols)
            top_3 = importances.nlargest(3)
            
            self.team_profiles[team] = {
                "top_features": top_3.index.tolist(),
                "weights": top_3.values.tolist()
            }
            
        print("Team Profiling Complete.")
        return self.team_profiles

class MatchPredictor:
    """
    Stage 2: Global Model to predict match outcome.
    Uses XGBoost.
    """
    def __init__(self):
        self.model = xgb.XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            use_label_encoder=False,
            eval_metric='mlogloss',
            random_state=42
        )
        self.feature_cols = []

    def train(self, df):
        print("Training Match Predictor (Stage 2 - XGBoost)...")
        
        df = df.sort_values('Date')
        
        self.feature_cols = [c for c in df.columns if "Rolling" in c or c == "IsHome"]
        
        X = df[self.feature_cols]
        y = df['Target']
        
        # Time Series Split Validation
        tscv = TimeSeriesSplit(n_splits=3)
        
        for fold, (train_index, test_index) in enumerate(tscv.split(X)):
            X_train, X_test = X.iloc[train_index], X.iloc[test_index]
            y_train, y_test = y.iloc[train_index], y.iloc[test_index]
            
            self.model.fit(X_train, y_train)
            preds = self.model.predict(X_test)
            acc = accuracy_score(y_test, preds)
            print(f"Fold {fold+1} Accuracy: {acc:.3f}")
            
        # Final Train
        print("Retraining on full dataset...")
        self.model.fit(X, y)
        print("Global Model Trained.")

    def predict_match(self, home_team, away_team, recent_stats_df):
        """
        Predicts specific match. Requires lookup of recent stats.
        """
        pass # To be implemented or handled via direct vector input in App

    def save(self, path="models/"):
        if not os.path.exists(path):
            os.makedirs(path)
        
        with open(f"{path}predictor.pkl", "wb") as f:
            pickle.dump(self.model, f)
        
        with open(f"{path}features.pkl", "wb") as f:
            pickle.dump(self.feature_cols, f)

if __name__ == "__main__":
    # Load processed data
    data_path = "data/processed_matches.csv"
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        
        # 1. Profile Teams
        profiler = TeamProfiler()
        profiles = profiler.train(df)
        
        if not os.path.exists("models"):
            os.makedirs("models")

        # Save Profiles
        with open("models/team_profiles.pkl", "wb") as f:
            pickle.dump(profiles, f)
            
        # 2. Train Predictor
        predictor = MatchPredictor()
        predictor.train(df)
        predictor.save()
        
        print("Pipeline Complete. Models saved.")
    else:
        print("processed_matches.csv not found.")
