import joblib
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from src.preprocess import get_X_y, balance_classes

def train(filepath='data/raw/ChurnZero_dataset_v1.csv'):
    print("Loading and preprocessing data...")
    X, y  = get_X_y(filepath)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Balancing classes with SMOTE...")
    X_res, y_res = balance_classes(X_train, y_train)

    print("Training XGBoost + LightGBM ensemble...")
    xgb_model = XGBClassifier(
        n_estimators=300, max_depth=6,
        learning_rate=0.05, subsample=0.8,
        eval_metric='logloss',
        random_state=42, n_jobs=-1
    )
    lgb_model = LGBMClassifier(
        n_estimators=300, max_depth=6,
        learning_rate=0.05, subsample=0.8,
        random_state=42, n_jobs=-1, verbose=-1
    )
    ensemble = VotingClassifier(
        estimators=[('xgb', xgb_model), ('lgb', lgb_model)],
        voting='soft'
    )
    ensemble.fit(X_res, y_res)

    # Evaluate
    preds = ensemble.predict(X_test)
    proba = ensemble.predict_proba(X_test)[:, 1]
    print("\n--- Model Performance ---")
    print(classification_report(y_test, preds))
    print(f"ROC-AUC: {roc_auc_score(y_test, proba):.4f}")

    # Save model and feature list
    joblib.dump(ensemble, 'models/ensemble.pkl')
    joblib.dump(list(X.columns), 'models/feature_cols.pkl')
    print("\nModel saved to models/ensemble.pkl")

if __name__ == '__main__':
    train()