"""Presentation regressions: safe markup, supplied scores, unchanged table data."""
import unittest
import pandas as pd
from pandas.testing import assert_frame_equal
from utils.components import player_card_html,pitch_summary_html
from utils.ui import render_neo_table


class OutputTarget:
    def __init__(self): self.html='';self.messages=[]
    def markdown(self,value,**kwargs): self.html+=value
    def info(self,value): self.messages.append(value)


class SharedComponentTests(unittest.TestCase):
    def test_player_card_escapes_every_display_field(self):
        markup=player_card_html(name='<script>bad</script>',team='A&B',value=0,
                                marker='C',status='" onclick="bad',cost=5.5)
        self.assertNotIn('<script>',markup)
        self.assertIn('&lt;script&gt;',markup)
        self.assertIn('A&amp;B',markup)
        self.assertIn('0 pts',markup)
        self.assertIn('aria-label="Captain"',markup)

    def test_captain_badge_does_not_change_supplied_points(self):
        markup=player_card_html(name='Player',value=6,marker='C')
        self.assertIn('6 pts',markup)
        self.assertNotIn('12 pts',markup)
        predicted=player_card_html(name='Player',value='4.25',unit='xP',bench=True)
        self.assertIn('4.25 xP',predicted)
        self.assertIn('player-card-bench',predicted)

    def test_summary_displays_supplied_totals_without_calculation(self):
        markup=pitch_summary_html(('Formation','4-3-3'),('Actual','70 pts','Predicted 62.94'),('Captain','A&B'))
        self.assertIn('70 pts',markup)
        self.assertIn('Predicted 62.94',markup)
        self.assertIn('A&amp;B',markup)

    def test_table_preserves_source_and_handles_nullable_values(self):
        df=pd.DataFrame({'Player':['<script>','B'],'xP':pd.Series([4.5,None],dtype='Float64')})
        original=df.copy(deep=True);target=OutputTarget()
        render_neo_table(df,target=target,max_height=300)
        assert_frame_equal(df,original)
        self.assertNotIn('<script>',target.html)
        self.assertIn('data-fpl-shared-table="true"',target.html)
        self.assertIn('aria-sort="none"',target.html)
        self.assertIn('history-mobile-card',target.html)
        self.assertIn('—',target.html)

    def test_empty_table_has_same_feedback_for_all_callers(self):
        target=OutputTarget();render_neo_table([],target=target,empty_message='Empty')
        self.assertEqual(target.messages,['Empty'])
        self.assertEqual(target.html,'')


if __name__=='__main__': unittest.main()
