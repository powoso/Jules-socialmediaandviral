import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

class MockSocialBladeCollector:
    """
    Simulates fetching social media stats from Social Blade.
    Generates synthetic data with different growth patterns.
    """

    def __init__(self, platform="youtube"):
        self.platform = platform

    def get_historical_data(self, username, days=365, growth_type=None):
        """
        Generates a DataFrame of historical daily follower/view counts.

        Args:
            username (str): The handle to fetch data for.
            days (int): Number of historical days to generate.
            growth_type (str): 'linear', 'exponential', 'logistic', or 'random'.
                               If None, randomly selects one.

        Returns:
            pd.DataFrame: DataFrame with columns ['date', 'followers', 'views']
        """
        if growth_type is None:
            growth_type = random.choice(['linear', 'exponential', 'logistic'])

        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        t = np.arange(len(dates))

        base_followers = 10000
        noise = np.random.normal(0, 50, size=len(dates))

        if growth_type == 'linear':
            # y = mx + c
            slope = random.randint(50, 500)
            followers = base_followers + slope * t + noise

        elif growth_type == 'exponential':
            # y = a * e^(bx)
            # Keeping growth moderate to be realistic
            rate = random.uniform(0.005, 0.02)
            followers = base_followers * np.exp(rate * t) + noise

        elif growth_type == 'logistic':
            # y = L / (1 + e^(-k(x-x0)))
            L = random.randint(500000, 2000000) # Carrying capacity
            k = random.uniform(0.05, 0.1) # Steepness
            x0 = days / 2 # Midpoint
            followers = L / (1 + np.exp(-k * (t - x0))) + base_followers + noise

        else:
            # Random walk
            steps = np.random.normal(100, 200, size=len(dates))
            followers = base_followers + np.cumsum(steps)

        # Ensure no negative followers
        followers = np.maximum(followers, 0).astype(int)

        # Mock views (correlated with followers but noisy)
        views = (followers * random.uniform(50, 200) + np.random.normal(0, 10000, size=len(dates))).astype(int)

        df = pd.DataFrame({
            'date': dates,
            'followers': followers,
            'views': views
        })

        return df

if __name__ == "__main__":
    collector = MockSocialBladeCollector()
    print("Linear Growth Sample:")
    print(collector.get_historical_data("user1", days=10, growth_type="linear"))
    print("\nExponential Growth Sample:")
    print(collector.get_historical_data("user2", days=10, growth_type="exponential"))
