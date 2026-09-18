# FPL Visual Themes

The dashboard has two independent appearance layers:

- **Colour mode:** Streamlit Light / Dark / System.
- **Visual style:** Neo Brutalism / Neumorphism / Claymorphism / Cybercore.

Change `ACTIVE_VISUAL_THEME` in `utils/theme.py`.

This is developer-controlled only. There is no user-facing theme selector,
no `session_state` theme value, no cookie/local-storage preference, and no
environment-variable override.

## Safety contract

Theme files may change only presentation:
- colours
- borders
- border radius
- shadows / glow
- gradients
- typography styling
- decorative pseudo-elements
- visual transitions

Theme files should **not** change structural behaviour:
- `display`
- `position`
- width / height constraints required by layout
- grid / flex structure
- overflow / scrolling
- z-index
- Streamlit state
- Python widget keys
- prediction / optimizer / transfer / chip logic

The base/page CSS remains responsible for layout and component mechanics.

`neo_brutalism.css` is intentionally a no-op in the initial migration so the
first introduction of this system is visually identical to the current site.
