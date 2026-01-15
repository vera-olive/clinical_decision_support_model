import pandas as pd

# Convert the condition - symptom matrix labels into heuristic odds multipliers
# For each symptom present, multiply a condition's score by the corresponding weight
ODDS_MULTIPLIERS = {
    "likely": 5.0,
    "possible": 2.0,
    "unlikely": 0.2,
    "": 1.0,  # blank/unknown = neutral
}


def normalize_scores(scores: pd.Series) -> pd.Series:
    """
    This function takes raw scores (one score per condition) and converts them into normalized probability-like values that sum to 1.
    Used in score_conditions() to create the normalized score column.
    """
    total = float(scores.sum())
    if total <= 0:
        return pd.Series([0.0] * len(scores), index=scores.index)
    return scores / total


def score_conditions(
    symptoms, # a symptom set 
    condition_symptom_matrix, # the matrix in the JSON file in /data
    label_to_odds=ODDS_MULTIPLIERS # the weights defined above used to convert labels in the matrix into multipliers
) -> pd.DataFrame:
    """
    This function scores each condition by multiplying odds for the observed symptoms.
    Returns a DataFrame sorted by score (descending) with a normalized probability score column.
    """
    # Clean symptom set: strip whitespace, drop blanks
    cleaned = [str(s).strip() for s in symptoms if s is not None and str(s).strip()]

    rows = []
    for condition, symptom_labels in condition_symptom_matrix.items():
        score = 1.0

        for s in cleaned:
            # Look up label for this symptom under this condition
            label = symptom_labels.get(s, "") # if missing, default to "" (neutral)
            # Assume each symptom contributes independently - the "naive" part
            score *= float(label_to_odds.get(label, 1.0)) 

        rows.append({"condition": condition, "score": score})
    
    # Sort conditions by descending scores - from most to least likely
    df = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
    df["normalized_score"] = normalize_scores(df["score"])
    return df


def predict_topk(
    symptoms, # a symptom set 
    condition_symptom_matrix, # the matrix in the JSON file in /data
    k=4, # the number of conditions listed
    score_threshold=None, # optional score threshold 
    label_to_odds=ODDS_MULTIPLIERS # the odds multipliers defined above
) -> list[str]:
    """
    This function returns the top-k conditions, optionally filtering by a normalized score threshold.
    """
    df = score_conditions(symptoms, condition_symptom_matrix, label_to_odds=label_to_odds)

    if score_threshold is not None:
        df = df[df["normalized_score"] >= score_threshold]

    return df["condition"].head(k).tolist()
