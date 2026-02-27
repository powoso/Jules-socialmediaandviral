from social_prediction.data_collection.social_blade import MockSocialBladeCollector
from social_prediction.analysis.growth_modeling import GrowthModeler
from datetime import datetime

def main():
    # 1. Setup
    collector = MockSocialBladeCollector()
    modeler = GrowthModeler()

    # 2. Define Query
    username = "RisingStar"
    days_history = 180
    current_date = datetime.now()

    print(f"--- Predicting Growth for {username} ---")

    # 3. Fetch Data (Simulated)
    # Let's try to simulate an Exponential growth scenario
    print("Fetching historical data...")
    df = collector.get_historical_data(username, days=days_history, growth_type="exponential")

    current_followers = df['followers'].iloc[-1]
    target_followers = int(current_followers * 1.5) # Predict when they hit 50% more

    print(f"Current Followers: {current_followers:,}")
    print(f"Target: {target_followers:,}")

    # 4. Fit Models
    print("Fitting growth models...")
    best_model = modeler.fit_best_model(df)
    print(f"Best fitting model detected: {best_model}")

    # 5. Predict
    prediction_date = modeler.predict_target_date(target_followers)

    if prediction_date:
        print(f"Prediction: {username} will hit {target_followers:,} followers on {prediction_date.strftime('%Y-%m-%d')}")
        days_until = (prediction_date - current_date).days
        print(f"(In approximately {days_until} days)")
    else:
        print(f"Prediction: {username} is unlikely to reach {target_followers:,} followers based on current {best_model} trajectory.")

    # 6. Try Logistic Scenario (Saturation)
    print("\n--- Scenario 2: Saturated Growth ---")
    df_log = collector.get_historical_data("OldStar", days=365, growth_type="logistic")
    current_followers_log = df_log['followers'].iloc[-1]
    # Try to predict a very high target that might be unreachable
    target_followers_log = int(current_followers_log * 5)

    print(f"Current Followers: {current_followers_log:,}")
    print(f"Target: {target_followers_log:,}")

    modeler_log = GrowthModeler()
    best_model_log = modeler_log.fit_best_model(df_log)
    print(f"Best fitting model detected: {best_model_log}")

    prediction_date_log = modeler_log.predict_target_date(target_followers_log)

    if prediction_date_log:
        print(f"Prediction: OldStar will hit {target_followers_log:,} followers on {prediction_date_log.strftime('%Y-%m-%d')}")
    else:
        print(f"Prediction: OldStar is unlikely to reach {target_followers_log:,} followers based on current {best_model_log} trajectory (likely saturated).")

if __name__ == "__main__":
    main()
