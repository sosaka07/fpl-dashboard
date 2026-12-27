"""Display-only fixture probabilities shared by Predictions and History."""

import math
import re


def _number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def percent(value):
    number = _number(value)
    return f'{number:.1f}%' if number is not None and 0 <= number <= 100 else '—'


def published_fixture_score(fixture):
    """Return the single scoreline and probability used by the fixture card."""
    for score_key, probability_key in (
        ('final_predicted_score', 'final_confidence'),
        ('most_likely_score', 'most_likely_prob'),
    ):
        match = re.fullmatch(r'\s*(\d+)\s*[-–:]\s*(\d+)\s*', str(fixture.get(score_key, '')))
        if match:
            return (int(match[1]), int(match[2])), fixture.get(probability_key)
    return None, None


def most_likely_exact_score(prediction):
    """Read the unconditional mode of the saved joint home/away goal grid."""
    grid = prediction.get('fixture_joint_score_grid')
    if not isinstance(grid, list) or not grid or not isinstance(grid[0], list) or not grid[0]:
        return None
    best, total, scores = -1., 0., []
    for home, row in enumerate(grid):
        if not isinstance(row, list) or len(row) != len(grid[0]):
            return None
        for away, value in enumerate(row):
            probability = _number(value)
            if probability is None or not 0 <= probability <= 1:
                return None
            total += probability
            if probability > best:
                best, scores = probability, []
            if probability == best:
                scores.append(f'{home}-{away}')
    if not math.isclose(total, 1., abs_tol=1e-5):
        return None
    return ' / '.join(scores), best * 100


# [KEYWORD: FIXTURE_CONFIDENCE_DISPLAY]
# Never infer 1X2 confidence from an exact score or silently combine outcomes.
# Saved percentages remain authoritative; missing legacy values stay unknown.
def fixture_confidence(prediction, home, away, actual=None):
    probabilities = [_number(prediction.get(key)) for key in
                     ('home_win_prob', 'draw_prob', 'away_win_prob')]
    labels = [f'{home} win', 'Draw', f'{away} win']
    result = dict(label='Unavailable', probability=None, other=None,
                  actual_label='Pending', actual_probability=None,
                  correct=None, brier=None)
    actual_index = None
    if actual:
        h, a = _number(actual.get('home_goals')), _number(actual.get('away_goals'))
        if h is not None and a is not None:
            actual_index = 0 if h > a else 2 if a > h else 1
            result['actual_label'] = labels[actual_index]
    if (any(p is None or not 0 <= p <= 100 for p in probabilities)
            or abs(sum(probabilities) - 100) > .15):
        return result
    top = max(probabilities)
    leaders = [i for i, p in enumerate(probabilities) if abs(p - top) < 1e-9]
    result.update(label=labels[leaders[0]] if len(leaders) == 1 else
                  'Joint favourites: ' + ' / '.join(labels[i] for i in leaders) + ' (each)',
                  probability=top, other=100 - top)
    if actual_index is not None:
        result.update(actual_probability=probabilities[actual_index],
                      correct=(leaders[0] == actual_index) if len(leaders) == 1 else None,
                      brier=sum((p / 100 - int(i == actual_index)) ** 2
                                for i, p in enumerate(probabilities)) / 3)
    return result


def history_outcome_display(prediction, confidence, home, away):
    return history_outcome_result(prediction, confidence, home, away)[:2]


def history_outcome_result(prediction, confidence, home, away):
    """Return the displayed prediction, its probability and its own result."""
    score, _ = published_fixture_score({'final_predicted_score': prediction.get('final_predicted_score')})
    label, probability = confidence['label'], confidence['probability']
    if (score is not None and score[0] == score[1]
            and label in (f'{home} win', f'{away} win') and probability is not None):
        # Both are disjoint outcomes from the validated, saved 1X2 distribution.
        correct = confidence['correct']
        if correct is not None:
            correct = correct or confidence['actual_label'] == 'Draw'
        return f'{label} or draw', min(100., probability + float(prediction['draw_prob'])), correct
    return label, probability, confidence['correct']
