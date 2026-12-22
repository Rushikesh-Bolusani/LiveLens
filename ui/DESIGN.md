# Design System: LiveLens

## 1. Visual Theme & Atmosphere
Calm, nocturnal, precise. A frozen, dimmed screen is the stage; the circled region is the only lit object. One luminous
gradient marks "the detector is working" and nothing else. Dense information, generous spacing, honest wording
("estimate, not proof").

## 2. Color Palette & Roles
- Night Ink (#0E0E11) page and dim backdrop base
- Graphite (#16161A) cards; Raised Graphite (#1D1D22) chips and secondary buttons; Highest (#26262C) hover, tracks
- Smoke Glass (rgba 22,22,26 at 72%, 24px blur) bottom sheet, live capsule, hint pill
- Hairline (white at 8%) borders
- Paper (#ECECF1) primary text; Ash (#A1A1AA) secondary; Slate (#6B6B76) tertiary labels
- Lens Gradient: Signal Blue (#4F8CFF) to Ultraviolet (#8B6CFF) to Orchid (#E25AA8) to Ember (#FF9A4D);
  used only on the edge glow, the selection scan, the stroke, the primary button, the selected chip ring, the meter
- Verdicts: Coral (#FF6B6B) likely AI; Honey (#FFD166) uncertain; Mint (#5EE6A0) likely human

## 3. Typography Rules
Segoe UI Variable (Display for the score, Text for UI). Score 56/60 semibold, tabular, gradient-tinted; verdict
20/28 semibold; body 14/20 regular Ash; labels 12/16 medium Slate. Two weights per card maximum.

## 4. Component Stylings
- Buttons: pill-shaped, 44px. Primary = Lens Gradient fill, Night Ink text, soft gradient bloom underneath that
  brightens on hover; secondary = Raised Graphite with hairline.
- Chips: pill-shaped, 36px, 10px apart, order Auto, Text, Image, Video, Audio; selected = gradient ring + white text.
- Sheet: glass, 28px top corners, drag handle, slides up with emphasized-decelerate (450ms).
- Selection: 20px rounded window cut out of the dim layer, white corner brackets, gradient scan line while checking.
- Live capsule: glass card, pulsing live dot, verdict + score, gradient sparkline over an uncertain band.

## 5. Layout Principles
4px grid; sheet max width 720px, centred at the bottom, 24px padding; 24px between groups; the selection is never
covered by the sheet (the backdrop scrolls up if needed).
