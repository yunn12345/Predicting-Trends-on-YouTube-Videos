import joblib
import numpy as np

log_reg_model = joblib.load("log_reg.pkl")
rf_model = joblib.load("rf_clf.pkl")

def main():
    print("YouTube Trending Prediction Tool")
    print("--------------------------------")
    print("guaranteed to trend shows a positive result")
    print("may not trend shows a negative result")
    print("Choose a model:")
    print("1 - Logistic Regression")
    print("2 - Random Forest")
    
    choice = input("Enter your choice (1 or 2): ").strip()
    if choice == "1":
        model = log_reg_model
        model_name = "Logistic Regression"
    elif choice == "2":
        model = rf_model
        model_name = "Random Forest"
    else:
        print("Invalid choice, defaulting to Random Forest")
        model = rf_model
        model_name = "Random Forest"

    video_view_count = float(input("Enter video view count: "))
    channel_view_count = float(input("Enter channel total view count: "))
    channel_subscriber_count = float(input("Enter channel subscriber count: "))
    video_duration_seconds = float(input("Enter video duration (seconds): "))

    X_new = np.array([[video_view_count,
                    channel_view_count,
                    channel_subscriber_count,
                    video_duration_seconds]])
    
    prediction = model.predict(X_new)[0]
    probability = model.predict_proba(X_new)[0][prediction]

    if prediction == 1:
        print(f"\n Prediction ({model_name}): GUARANTEED TO TREND Probability: {probability:.2f}")
    else:
        print(f"\n Prediction ({model_name}): MAY NOT TREND Probability: {probability:.2f}")

if __name__ == "__main__":
    main()