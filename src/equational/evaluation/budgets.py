"""Audit receiver output caps against provider usage."""


def audit_receiver_budgets(predictions):
    """Check reported completion usage against the full receiver output cap."""
    checked, missing, mismatches = 0, 0, []
    for row in predictions:
        budget, usage = row.get("budget"), row.get("usage") or {}
        if budget is None:
            continue
        completion = usage.get("completion_tokens")
        if completion is None:
            missing += 1
            continue
        checked += 1
        if completion > budget["completion_limit"] or budget["completion_limit"] != budget["total_tokens"]:
            mismatches.append({"receiver": row["receiver"], "question_id": row["question_id"],
                               "completion_tokens": completion, "allocation": budget})
    return {"mode": "completion_only", "checked_answers": checked,
            "missing_usage": missing, "mismatches": mismatches,
            "verified": bool(checked) and not missing and not mismatches}
