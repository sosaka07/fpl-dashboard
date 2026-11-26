"""Shared, escaped presentation markup. No scoring, state, or persistence."""
from html import escape
from pathlib import Path

COMPONENT_CSS = Path(__file__).resolve().parents[1]/'styles/components.css'


# ==============================================================================
# [KEYWORD: SHARED_PLAYER_CARD]
# Team and History supply their already-computed values. Captain badges are
# labels only; this renderer never doubles points or changes the selected squad.
# Keep click handling in the caller's native Streamlit button/callback.
# ==============================================================================
def player_card_html(*, name, team='', value=None, unit='pts', marker='',
                     status='', cost=None, position='', bench=False, empty=False):
    esc=lambda v:escape(str(v if v is not None else ''),quote=True)
    classes='fpl-player-card '+('player-card-bench' if bench else 'player-card')
    if empty:
        classes+=' fpl-player-card--empty'
    label='—' if value is None else str(value)
    club=str(team or '')
    detail=club+(f' · £{cost:.1f}m' if cost is not None else '')
    title=' · '.join(str(v) for v in (name,position,club,status) if v)
    badge=(f'<span class="fpl-player-marker" aria-label="{esc("Captain" if marker=="C" else "Vice captain" if marker=="VC" else marker)}">{esc(marker)}</span>' if marker else '')
    return (f'<div class="{classes}" title="{esc(title)}" data-fpl-component="player-card">{badge}'
            f'<div class="fpl-player-name">{esc("Empty slot" if empty else name)}</div>'
            f'<div class="fpl-player-club">{esc("Tap to replace" if empty else detail)}</div>'
            f'<span class="fpl-player-score">{esc(label)} {esc(unit)}</span></div>')


def component_styles():
    """The same stylesheet is used in the document and embedded table frames."""
    return COMPONENT_CSS.read_text(encoding='utf-8')


# [KEYWORD: SHARED_PITCH_SUMMARY] Values arrive precomputed from the caller.
def summary_panel_html(title,value,*,main=False,detail=''):
    modifier=' history-pitch-summary-panel--main' if main else ''
    extra=f'<div class="history-pitch-summary-detail">{escape(str(detail))}</div>' if detail else ''
    return (f'<div class="history-pitch-summary-panel{modifier}">'
            f'<div class="history-pitch-summary-label">{escape(str(title))}</div>'
            f'<div class="history-pitch-summary-value">{escape(str(value))}</div>{extra}</div>')


def pitch_summary_html(left,main,right):
    return ('<div class="history-pitch-summary">'+
            summary_panel_html(*left[:2],detail=left[2] if len(left)>2 else '')+
            summary_panel_html(*main[:2],main=True,detail=main[2] if len(main)>2 else '')+
            summary_panel_html(*right[:2],detail=right[2] if len(right)>2 else '')+'</div>')
