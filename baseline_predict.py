import pandas as pd
from datetime import datetime
from model import LoanPredictor
from test_samples import TEST_SAMPLES

def run_baseline():
    # Initialize the predictor (uses model.py logic)
    predictor = LoanPredictor()
    results = []

    print("\n" + "="*60)
    print("🚀 GENERATING IDENTICAL BASELINE OUTPUT")
    print("="*60)

    for sample in TEST_SAMPLES:
        # Create a copy to avoid modifying the original list
        feat = sample.copy()
        name = feat.pop("name")

        # Get prediction from the central model logic
        prediction, probability = predictor.predict_single(feat)

        # FORMATTING TO MATCH YOUR SINGLE PREDICTION OUTPUT
        status = "✅ LOAN APPROVED" if prediction == 1 else "❌ LOAN REJECTED"
        app_prob = f"{probability * 100:.1f}%"
        rej_prob = f"{(1 - probability) * 100:.1f}%"

        # Print to terminal - This will now match your single output style
        print(f"\nResult for: {name}")
        print(f"{status}")
        print(f"Approval Probability: {app_prob}")
        print(f"Rejection Probability: {rej_prob}")

        # Store results for the CSV
        report_row = sample.copy()
        report_row["prediction"] = status
        report_row["approval_probability"] = app_prob
        report_row["rejection_probability"] = rej_prob
        report_row["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        results.append(report_row)

    # Save to CSV
    pd.DataFrame(results).to_csv("baseline_predictions.csv", index=False)
    print("\n" + "="*60)
    print("✅ baseline_predictions.csv created successfully.")
    print("="*60)

if __name__ == "__main__":
    run_baseline()