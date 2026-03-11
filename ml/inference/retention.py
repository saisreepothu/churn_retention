from __future__ import annotations

import pandas as pd


def recommend_retention_action(row: pd.Series) -> dict[str, object]:
    prob = float(row.get("churn_probability", 0.0))
    value = float(row.get("monetary", 0.0))
    risk_value = float(row.get("revenue_at_risk_proxy", 0.0))
    payment_fail = float(row.get("payment_failure_rate", 0.0))
    support_rate = float(row.get("support_ticket_rate", 0.0))
    discount_dependency = float(row.get("discount_usage_rate", 0.0))

    if prob < 0.3:
        action = "no_intervention"
        reason = "Low churn risk and stable behavior."
        priority = "low"
        impact = risk_value * 0.03
    elif payment_fail > 0.12:
        action = "payment_recovery_reminder"
        reason = "High payment friction is a primary churn driver."
        priority = "high"
        impact = risk_value * 0.2
    elif support_rate > 0.01:
        action = "proactive_support_outreach"
        reason = "Frequent support usage suggests unresolved friction."
        priority = "high"
        impact = risk_value * 0.18
    elif discount_dependency > 0.65 and value > 200:
        action = "targeted_discount_credit"
        reason = "Retention depends on promo sensitivity for a valuable customer."
        priority = "medium"
        impact = risk_value * 0.15
    elif value > 500 and prob > 0.55:
        action = "loyalty_upgrade_incentive"
        reason = "High-value customer with elevated churn probability."
        priority = "critical"
        impact = risk_value * 0.25
    else:
        action = "onboarding_education_email"
        reason = "Moderate risk likely linked to activation and product adoption."
        priority = "medium"
        impact = risk_value * 0.1

    return {
        "action": action,
        "reason": reason,
        "priority": priority,
        "expected_business_impact": round(float(impact), 2),
        "rule_trace": {
            "churn_probability": prob,
            "customer_value": value,
            "revenue_at_risk_proxy": risk_value,
            "payment_failure_rate": payment_fail,
            "support_ticket_rate": support_rate,
            "discount_usage_rate": discount_dependency,
        },
    }
