"""Display-only fixture probabilities shared by Predictions and History."""

import math


def _number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def percent(value):
    number = _number(value)
    return f'{number:.1f}%' if number is not None and 0 <= number <= 100 else '—'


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
