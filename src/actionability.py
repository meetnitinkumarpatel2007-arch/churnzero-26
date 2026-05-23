def compute_clv(balance, salary, tenure, products):
    """Customer Lifetime Value estimate (simplified)"""
    base   = (balance * 0.02) + (salary * 0.05)
    growth = (tenure / 12 + 1) * products
    return round(base * growth, 2)

def actionability_score(p_churn, clv, p_success=0.65):
    """Actionability = P(Churn) x CLV x P(Success)"""
    return round(p_churn * clv * p_success, 2)

def segment(p_churn, clv, churn_thresh=0.70, clv_thresh=100000):
    """Returns (segment_name, color_class, recommended_action)"""
    high_risk = p_churn >= churn_thresh
    high_val  = clv >= clv_thresh

    if high_risk and high_val:
        return ("High Value, High Risk", "danger", "Immediate RM intervention — call within 24 hours. Offer custom fee waivers.")
    elif not high_risk and high_val:
        return ("High Value, Low Risk", "success", "Reward and cross-sell. Maintain loyalty by soft-pitching wealth management.")
    elif high_risk and not high_val:
        return ("Low Value, High Risk", "warning", "Automated nudge only — zero human cost. Send cashback or UPI incentive.")
    else:
        return ("Low Value, Low Risk", "info", "Monitor only. Avoid spending marketing or operational budget here.")

def retention_budget(clv):
    """Returns (suggested_spend_inr, action_protocol)"""
    if clv > 2500000:
        return 5000, "Personal Relationship Manager Visit"
    elif clv > 150000:
        return 1500, "Card Fee Waiver / Pre-approved Loan Offer"
    elif clv > 50000:
        return 200,  "Automated Cashback / Reward Points Campaign"
    else:
        return 0,    "Let churn — cost to retain exceeds value"