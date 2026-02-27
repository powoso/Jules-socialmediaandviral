import numpy as np
from scipy.optimize import curve_fit
import pandas as pd
from datetime import datetime, timedelta

def linear_func(x, a, b):
    return a * x + b

def exponential_func(x, a, b, c):
    # y = a * e^(bx) + c
    return a * np.exp(b * x) + c

def logistic_func(x, L, k, x0, c):
    # y = L / (1 + e^(-k(x-x0))) + c
    return L / (1 + np.exp(-k * (x - x0))) + c

class GrowthModeler:
    """
    Fits growth models to time-series data and predicts future values.
    """

    def __init__(self):
        self.models = {
            'linear': linear_func,
            'exponential': exponential_func,
            'logistic': logistic_func
        }
        self.best_model_name = None
        self.best_params = None
        self.fitted_data_start_date = None

    def fit_best_model(self, df):
        """
        Fits all models and selects the best one based on RMSE.

        Args:
            df (pd.DataFrame): DataFrame with 'date' and 'followers'.

        Returns:
            str: Name of the best fitting model.
        """
        self.fitted_data_start_date = df['date'].min()

        # Convert dates to numerical values (days since start)
        x_data = (df['date'] - self.fitted_data_start_date).dt.days.values
        y_data = df['followers'].values

        best_rmse = float('inf')

        for name, func in self.models.items():
            try:
                # Provide initial guesses to help curve_fit converge
                p0 = None
                if name == 'exponential':
                    # Guess: a=y[0], b=small positive, c=0
                    p0 = [max(1, y_data[0]), 0.01, 0]
                elif name == 'logistic':
                    # Guess: L=max(y), k=0.1, x0=midpoint, c=min(y)
                    p0 = [max(y_data), 0.1, np.median(x_data), min(y_data)]

                # Fit the model
                popt, pcov = curve_fit(func, x_data, y_data, p0=p0, maxfev=10000)

                # Calculate RMSE
                y_pred = func(x_data, *popt)
                rmse = np.sqrt(np.mean((y_data - y_pred)**2))

                if rmse < best_rmse:
                    best_rmse = rmse
                    self.best_model_name = name
                    self.best_params = popt

            except Exception as e:
                # print(f"Failed to fit {name}: {e}")
                continue

        return self.best_model_name

    def predict_target_date(self, target_followers):
        """
        Predicts the date when the follower count will reach the target.

        Args:
            target_followers (int): The follower count to reach.

        Returns:
            datetime: Predicted date, or None if unreachable/infinite.
        """
        if not self.best_model_name:
            raise ValueError("No model has been fitted yet.")

        func = self.models[self.best_model_name]
        params = self.best_params

        # Find x where f(x) = target_followers
        # Since these functions are monotonic (mostly), we can use a numerical search or algebra.
        # For simplicity and robustness with complex functions, let's just project forward.

        # Limit projection to 10 years (3650 days) to avoid infinite loops
        max_days = 3650

        # Check current value at end of fitting period
        # We need to know what x corresponds to 'now' relative to start date?
        # But prediction is usually from 'now' onwards.
        # Actually, let's just solve f(x) = target for x > 0.

        # Algebraic solutions are cleaner if possible, but numerical is easier to implement generally.
        # Let's try to project day by day efficiently? No, too slow.
        # Let's use scipy.optimize.root or fsolve?

        from scipy.optimize import fsolve

        def equation(x):
            return func(x, *params) - target_followers

        # Start search from end of known data (assumed reasonable x)
        # We don't have x_data stored, but we can guess x=100, 200...
        # A reasonable starting guess is the last day of data + 30 days
        # But we don't have that info stored. Let's assume we are predicting forward.
        # Actually, let's take a large range scan.

        # Better: Since functions are monotonic, just evaluate at large T.
        # If f(T) < target (and increasing), then we might never reach it (logistic asymptote).

        # Check logistic asymptote
        if self.best_model_name == 'logistic':
             L, k, x0, c = params
             asymptote = L + c
             if target_followers >= asymptote:
                 return None # Will never reach

        # Try to solve
        # Initial guess: 365 days from start
        x_solution = fsolve(equation, 365)

        if x_solution[0] < 0:
             # Maybe it was reached in the past? Or bad fit.
             # Try another guess further out
             x_solution = fsolve(equation, 1000)

        days_to_reach = int(x_solution[0])

        if days_to_reach < 0:
             # Still negative? Maybe target is lower than current?
             # If target is lower than current and growth is positive, we passed it.
             # But the prompt asks "Will X hit Y?" usually implying Y > current.
             return None # Ambiguous or past

        prediction_date = self.fitted_data_start_date + timedelta(days=days_to_reach)
        return prediction_date

    def get_prediction_details(self, days_forward=30):
        """
        Returns prediction points for plotting or analysis.
        """
        if not self.best_model_name:
            return None

        # ... implementation for plotting data ...
        pass
