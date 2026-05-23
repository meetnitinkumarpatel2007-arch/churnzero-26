import pandas as pd


def get_executive_metrics(df: pd.DataFrame) -> dict:
    """
    Compute portfolio-level churn metrics from the predictions dataframe.

    Parameters
    ----------
    df : DataFrame with columns [customer_id, churn_prediction, churn_probability]

    Returns
    -------
    dict with keys: total, high_risk, medium_risk, low_risk,
                    avg_probability, high_risk_pct
    """
    total       = len(df)
    high_risk   = df[df['churn_probability'] > 0.70]
    medium_risk = df[(df['churn_probability'] >= 0.30) & (df['churn_probability'] <= 0.70)]
    low_risk    = df[df['churn_probability'] < 0.30]

    return {
        "total":         total,
        "high_risk":     len(high_risk),
        "medium_risk":   len(medium_risk),
        "low_risk":      len(low_risk),
        "avg_probability": float(df['churn_probability'].mean()),
        "high_risk_pct": len(high_risk) / total * 100 if total > 0 else 0,
    }


def get_top_at_risk(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return the n highest-risk customers sorted by churn probability."""
    return (
        df.nlargest(n, 'churn_probability')
          [['customer_id', 'churn_probability', 'churn_prediction']]
          .reset_index(drop=True)
    )
