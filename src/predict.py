import pandas as pd
import joblib
import os
from src.preprocess import preprocess

def predict():
    print("Loading test data...")
    test_filepath = "data/raw/ChurnZero_test_v1.csv"
    
    # Check if the test file exists
    if not os.path.exists(test_filepath):
        print(f"❌ Error: Could not find {test_filepath}. Make sure it is in data/raw/")
        return

    # 1. Preprocess test data (is_training=False ensures we keep the customer_id)
    df_test = preprocess(test_filepath, is_training=False)
    
    # Save IDs and separate the features
    customer_ids = df_test['customer_id']
    X_test = df_test.drop(columns=['customer_id'])

    print("Loading trained model...")
    # 2. Load the trained model and expected columns
    try:
        model = joblib.load("models/ensemble.pkl")
        expected_cols = joblib.load("models/feature_cols.pkl")
    except FileNotFoundError:
        print("❌ Error: Model files not found. Did you run 'python -m src.train' first?")
        return

    # 3. Align columns (Critical step for test data)
    # If the test set is missing any dummy columns the model expects, add them as 0
    missing_cols = set(expected_cols) - set(X_test.columns)
    for c in missing_cols:
        X_test[c] = 0
        
    # Reorder columns to match exactly what the model saw during training
    X_test = X_test[expected_cols]

    print("Generating AI predictions...")
    # 4. Predict probabilities (churn risk %) and absolute predictions (0 or 1)
    probabilities = model.predict_proba(X_test)[:, 1] 
    predictions = model.predict(X_test)

    # 5. Create final output dataframe specifically formatted for your Streamlit app
    output_df = pd.DataFrame({
        'customer_id': customer_ids,
        'churn_prediction': predictions,
        'churn_probability': probabilities
    })

    # 6. Save as churn.csv 
    output_path = "ChurnZero_nandevent125_Predictions.csv"
    output_df.to_csv(output_path, index=False)
    print(f"✅ Success! Predictions generated and saved to {output_path}")

if __name__ == "__main__":
    predict()