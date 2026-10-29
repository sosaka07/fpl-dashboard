"""Fail fast on incompatible pipeline outputs; run automatically after team generation.

Validates saved fixture probabilities and the shared team's relation to them.
This is a structural regression test, not an accuracy claim.
"""
import json
import math
from pathlib import Path
from audit_team_output import validate

ROOT = Path(__file__).resolve().parent


def check():
    fixtures = json.loads((ROOT / 'fpl_fixture_predictions.json').read_text(encoding='utf-8'))
    team = json.loads((ROOT / 'fpl_optimal_team.json').read_text(encoding='utf-8'))
    assert isinstance(fixtures, list) and fixtures, 'Missing fixture predictions'
    fixture_gws = {int(f['event']) for f in fixtures}
    assert len(fixture_gws) == 1, f'Mixed gameweeks in next-GW fixture output: {fixture_gws}'
    gw = next(iter(fixture_gws))
    assert int(team['source_gameweek']) == gw, 'Team/fixture gameweek mismatch'
    assert len({(f['home_team'], f['away_team']) for f in fixtures}) == len(fixtures), 'Duplicate fixtures'
    for f in fixtures:
        probs = [float(f[k]) for k in ('home_win_prob', 'draw_prob', 'away_win_prob')]
        assert all(math.isfinite(v) and 0 <= v <= 100 for v in probs), f'Invalid 1X2: {f["home_team"]}'
        assert abs(sum(probs) - 100) < 0.15, f'Unnormalized 1X2: {f["home_team"]}'
        for k in ('predicted_home_xg', 'predicted_away_xg'):
            val = float(f[k])
            assert math.isfinite(val) and 0 <= val < 12, f'Invalid xG {k}'
        for k in ('home_cs_prob', 'away_cs_prob'):
            v = float(f[k]); assert math.isfinite(v) and 0 <= v <= 100, f'Invalid CS {k}'
        score = f['final_predicted_score'].split('-')
        assert len(score) == 2 and all(x.strip().isdigit() for x in score), 'Invalid representative score'
    # The saved matrix must agree with the underlying fixture engine for the
    # next gameweek.  This is a data-contract check, not a second FDR model.
    matrix_path = ROOT / 'fdr_horizon_matrix.json'
    assert matrix_path.exists(), 'Missing fixture matrix (pipeline ordering?)'
    matrix = json.loads(matrix_path.read_text(encoding='utf-8'))
    assert isinstance(matrix.get('teams'), dict) and len(matrix['teams']) >= 18, 'Incomplete fixture matrix'
    matrix_fixtures = {
        (team, int(f['gw'])): f
        for team, rec in matrix['teams'].items()
        for f in rec.get('fixtures', []) if f.get('gw') is not None
    }
    for row in fixtures:
        for club, opponent, goals, conceded in (
            (row['home_team'], row['away_team'], row['predicted_home_xg'], row['predicted_away_xg']),
            (row['away_team'], row['home_team'], row['predicted_away_xg'], row['predicted_home_xg']),
        ):
            item = matrix_fixtures.get((club, gw))
            assert item is not None, f'Missing GW{gw} matrix record for {club}'
            assert item['opponent'] == opponent, f'Incorrect fixture opponent for {club}'
            for field in ('dynamic_fdr', 'relative_fdr', 'own_strength_input', 'opponent_strength_input'):
                assert item.get(field) is not None, f'Missing {field} for {club} GW{gw}'
            for key, value in (('predicted_goals_scored',goals),('predicted_goals_conceded',conceded)):
                assert abs(float(item[key])-float(value)) < .01, f'Matrix {key} differs from fixture forecast for {club}'
    result = validate(team)
    assert float(team['captain_adjusted_total_xp']) >= float(team['total_xp']), 'Captain-adjusted total below XI total'
    captain = next(p for p in team['starting_xi'] if int(p['id']) == int(team['captain_id']))
    assert math.isfinite(float(team['captain_adjusted_total_xp'])), 'Nonfinite adjusted total'
    print(f'[Pipeline regression] PASS GW{gw}: {len(fixtures)} fixtures, legal XI, normalized outcomes, valid xG/CS; {result["formation"]}; £{result["cost"]:.1f}m')
    for note in result['warnings']:
        print('[Risk note]', note)
    return {'gameweek': gw, 'fixtures': len(fixtures), **result}

if __name__ == '__main__':
    check()
