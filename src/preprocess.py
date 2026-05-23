import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE

def engineer_features(df):
    """Derive behavioural momentum features from raw customer columns."""
    
    # Safely compute features only if the raw columns exist
    if 'avg_monthly_balance' in df.columns:
        df['balance_trend'] = df['avg_monthly_balance'] * 0.05
        df['salary_stopped'] = (df['avg_monthly_balance'] < 5000).astype(int)

    if 'number_of_products' in df.columns:
        df['digital_drop'] = (df['number_of_products'] < 2).astype(int)

    if 'annual_income' in df.columns and 'avg_monthly_balance' in df.columns:
        # Fill annual income early just for the calculation
        income_filled = df['annual_income'].fillna(df['annual_income'].median())
        df['credit_util_custom'] = df['avg_monthly_balance'] / (income_filled + 1)

    if 'tenure_months' in df.columns and 'age' in df.columns:
        df['tenure_velocity'] = df['tenure_months'] / np.maximum(df['age'] - 17, 1)

    if all(c in df.columns for c in ['digital_engagement_index', 'number_of_products', 'credit_card_flag']):
        df['engagement_score'] = (
            df['digital_engagement_index'] * df['number_of_products'] * df['credit_card_flag']
        )
        
    return df

def preprocess(filepath, is_training=True):
    """Load, clean, encode and engineer features from the raw dataset."""
    df = pd.read_csv(filepath)

    # Separate customer_id. We drop it for training, but keep it for test predictions.
    if 'customer_id' in df.columns:
        customer_ids = df['customer_id']
        df = df.drop(columns=['customer_id'])
    else:
        customer_ids = None

    categorical_cols = [
        'gender', 'marital_status', 'education_level', 'occupation_type',
        'income_band', 'income_category', 'city_tier', 'region',
        'customer_segment', 'onboarding_channel', 'relationship_type',
        'primary_account_type', 'card_category',
        'competitor_bank_offer_awareness', 'customer_feedback_sentiment'
    ]
    
    # 1. Fill missing values for categorical columns BEFORE encoding
    existing_cats = [c for c in categorical_cols if c in df.columns]
    for col in existing_cats:
        df[col] = df[col].fillna("Unknown")

    # 2. Convert to Dummy Variables (One-Hot Encoding)
    df = pd.get_dummies(df, columns=existing_cats, drop_first=True)

    # 3. Feature Engineering
    df = engineer_features(df)

    # 4. Fill missing values for all remaining numerical columns
    df = df.fillna(df.median(numeric_only=True))

    # Re-attach customer_id ONLY if we are preprocessing the test set
    if not is_training and customer_ids is not None:
        df.insert(0, 'customer_id', customer_ids)

    return df

def get_X_y(filepath):
    """Return feature matrix X and target vector y from the training dataset."""
    # Note: is_training=True drops customer_id
    df = preprocess(filepath, is_training=True)
    
    if 'churn' not in df.columns:
        raise KeyError("Target column 'churn' not found. Make sure you are loading the training CSV.")

    X  = df.drop('churn', axis=1)   # target column is 'churn'
    y  = df['churn']
    return X, y

def balance_classes(X, y):
    """Oversample the minority class with SMOTE to address class imbalance."""
    sm = SMOTE(random_state=42)
    return sm.fit_resample(X, y)