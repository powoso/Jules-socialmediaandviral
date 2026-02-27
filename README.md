# Social Prediction Market System

This project is a Python-based system for analyzing social media growth trends and predicting future milestones. It is designed to support prediction markets by answering questions like "Will X hit Y followers?" or "Will video reach X views?".

## Features

*   **Data Collection**:
    *   `MockSocialBladeCollector`: Generates synthetic historical follower and view data using realistic growth patterns (linear, exponential, logistic). This simulates fetching data from Social Blade.
*   **Growth Modeling**:
    *   `GrowthModeler`: Fits Linear, Exponential, and Logistic growth models to time-series data using `scipy.optimize.curve_fit`.
    *   Automatically selects the best-fitting model based on Root Mean Square Error (RMSE).
*   **Prediction**:
    *   Predicts the date when a target follower count will be reached based on the best-fitting model.
    *   Handles cases where growth saturates (e.g., Logistic model) and the target is unreachable.

## Installation

1.  Clone the repository.
2.  Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the main script to see a demonstration:

```bash
python main.py
```

This will:
1.  Generate mock historical data for a user ("RisingStar").
2.  Fit growth models to the data.
3.  Predict when the user will reach a target follower count (1.5x current).
4.  Run a second scenario ("OldStar") with logistic growth to demonstrate saturation detection.

## Testing

Run the unit tests to verify functionality:

```bash
python -m unittest tests/test_growth_modeling.py
```

## Project Structure

*   `social_prediction/data_collection/`: Contains data collection modules (currently `social_blade.py` with mock implementation).
*   `social_prediction/analysis/`: Contains analysis modules (`growth_modeling.py` for curve fitting and prediction).
*   `tests/`: Contains unit tests.
*   `main.py`: Entry point for demonstration.
