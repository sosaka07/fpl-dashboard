import json
import math

def parse_scoreline(score_str: str) -> str:
    """Converts a scoreline string 'H-A' into a 1X2 outcome symbol ('H', 'D', 'A')."""
    try:
        parts = str(score_str).split('-')
        h_goals, a_goals = int(parts[0]), int(parts[1])
        if h_goals > a_goals:
            return 'H'
        elif a_goals > h_goals:
            return 'A'
        else:
            return 'D'
    except Exception:
        return None

def evaluate_predictions(predictions_data: list, actuals_data: list):
    """
    Evaluates 1X2 outcome accuracy without needing scikit-learn.
    """
    actuals_map = {
        (item['home_team'].strip().lower(), item['away_team'].strip().lower()): item['actual_score']
        for item in actuals_data
    }

    labels = ['H', 'D', 'A']
    counts = {l: {'tp': 0, 'pred_total': 0, 'actual_total': 0} for l in labels}
    confusion_matrix = {row: {col: 0 for col in labels} for row in labels}
    
    total_evaluated = 0
    brier_sum = 0.0
    has_probs = True

    for pred in predictions_data:
        key = (pred['home_team'].strip().lower(), pred['away_team'].strip().lower())
        
        if key not in actuals_map:
            continue

        actual_outcome = parse_scoreline(actuals_map[key])
        predicted_outcome = parse_scoreline(pred['final_predicted_score'])

        if actual_outcome and predicted_outcome:
            total_evaluated += 1
            confusion_matrix[actual_outcome][predicted_outcome] += 1
            
            counts[actual_outcome]['actual_total'] += 1
            counts[predicted_outcome]['pred_total'] += 1
            
            if actual_outcome == predicted_outcome:
                counts[actual_outcome]['tp'] += 1

            # Brier Score computation
            if all(k in pred for k in ['home_win_prob', 'draw_prob', 'away_win_prob']):
                prob_map = {
                    'H': pred['home_win_prob'],
                    'D': pred['draw_prob'],
                    'A': pred['away_win_prob']
                }
                for l in labels:
                    target = 1.0 if l == actual_outcome else 0.0
                    brier_sum += (prob_map[l] - target) ** 2
            else:
                has_probs = False

    if total_evaluated == 0:
        print("❌ No matching completed fixtures found between predictions and actuals.")
        return

    total_correct = sum(counts[l]['tp'] for l in labels)
    accuracy = (total_correct / total_evaluated) * 100.0

    print("\n" + "=" * 60)
    print(" ⚽ 1X2 MATCH OUTCOME EVALUATION REPORT")
    print("=" * 60)
    print(f"Total Evaluated Matches: {total_evaluated}")
    print(f"Overall 1X2 Accuracy:  {accuracy:.2f}%\n")

    # Metrics Table
    print(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<8}")
    print("-" * 60)
    
    for l in labels:
        name = "Home Win (H)" if l == 'H' else ("Draw (D)" if l == 'D' else "Away Win (A)")
        tp = counts[l]['tp']
        p_tot = counts[l]['pred_total']
        a_tot = counts[l]['actual_total']

        precision = (tp / p_tot) if p_tot > 0 else 0.0
        recall = (tp / a_tot) if a_tot > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        print(f"{name:<15} {precision:<12.2f} {recall:<12.2f} {f1:<12.2f} {a_tot:<8}")

    print("-" * 60)

    # Confusion Matrix Output
    print("\n--- Confusion Matrix ---")
    print(f"{'Actual \\ Pred':<15} {'Pred H':<10} {'Pred D':<10} {'Pred A':<10}")
    for row in labels:
        row_name = f"Actual {row}"
        print(f"{row_name:<15} {confusion_matrix[row]['H']:<10} {confusion_matrix[row]['D']:<10} {confusion_matrix[row]['A']:<10}")

    if has_probs:
        mean_brier = brier_sum / total_evaluated
        print("\n" + "-" * 60)
        print(f"Multi-class Brier Score: {mean_brier:.4f} (Lower is better, 0.0 = perfect)")
    print("=" * 60)


if __name__ == "__main__":
    sample_predictions = [
        {"home_team": "Arsenal", "away_team": "Coventry City", "final_predicted_score": "3-0", "home_win_prob": 0.78, "draw_prob": 0.14, "away_win_prob": 0.08},
        {"home_team": "Hull City", "away_team": "Man Utd", "final_predicted_score": "0-1", "home_win_prob": 0.18, "draw_prob": 0.25, "away_win_prob": 0.57},
        {"home_team": "Everton", "away_team": "Crystal Palace", "final_predicted_score": "2-1", "home_win_prob": 0.45, "draw_prob": 0.30, "away_win_prob": 0.25},
        {"home_team": "Ipswich Town", "away_team": "Sunderland", "final_predicted_score": "1-1", "home_win_prob": 0.35, "draw_prob": 0.38, "away_win_prob": 0.27},
        {"home_team": "Nott'm Forest", "away_team": "Leeds", "final_predicted_score": "2-2", "home_win_prob": 0.33, "draw_prob": 0.36, "away_win_prob": 0.31},
    ]

    sample_actuals = [
        {"home_team": "Arsenal", "away_team": "Coventry City", "actual_score": "2-0"},
        {"home_team": "Hull City", "away_team": "Man Utd", "actual_score": "1-2"},
        {"home_team": "Everton", "away_team": "Crystal Palace", "actual_score": "1-1"},
        {"home_team": "Ipswich Town", "away_team": "Sunderland", "actual_score": "0-0"},
        {"home_team": "Nott'm Forest", "away_team": "Leeds", "actual_score": "2-1"},
    ]

    evaluate_predictions(sample_predictions, sample_actuals)
