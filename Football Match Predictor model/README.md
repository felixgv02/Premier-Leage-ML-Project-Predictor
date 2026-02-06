# Premier League Dynamic Match Predictor (2023-2024)

An advanced AI-powered match predictor that uses a Two-Stage Machine Learning approach to adapt to each team's tactical identity.

## Hypothesis
*   **Stage 1 (TeamProfiler)**: Analyses each team individually to identify key winning factors.
*   **Stage 2 (MatchPredictor)**: Uses an XGBoost model to predict match outcomes based on team insights.

## Installation

1.  **Dependencies**:
    Ensure you have Python installed. Install the required packages:
    ```bash
    pip install pandas requests beautifulsoup4 scikit-learn xgboost streamlit matplotlib seaborn
    ```

2.  **Data**:
    The project uses `data/matches.csv`.

## Usage

1.  **Process Data & Train Models**:
    Run the pipeline to process data and train the models:
    ```bash
    python src/data_collection.py
    python src/model.py
    ```

2.  **Launch the App**:
    Start the Streamlit interface:
    ```bash
    python -m streamlit run src/app.py
    ```

3.  **Predict**:
    Select a Home Team and Away Team from the sidebar and click **Predict Match**.

## Project Structure
*   `src/data_collection.py`: Data ingestion and Feature Engineering.
*   `src/model.py`: Training the TeamProfiler and MatchPredictor.
*   `src/app.py`: Web Interface.
*   `data/`: Contains match data.
*   `models/`: Saved ML models.
