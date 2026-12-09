---
name: photo-notes-poster
description: >-
  Turn any uploaded photo into an editorial "photo + generous whitespace + handwritten notes" poster
  (杂志感留白排版 / 手写字 / 图片+留白+手写文字), rendered purely with code (Pillow + numpy),
  never with an image-generation model. English handwriting only. Use when the user wants a photo laid
  out on paper with hand-drawn frame lines, handwritten English captions or poems, circled words,
  arrows, underlines or a pencil smear, e.g. 「把这张图做成留白+手写字的效果」.
---

# Photo Notes Poster (code-to-image)

Makes a 3:4 poster: the photo sits on off-white paper, with sketchy pencil frame lines, handwritten
text blocks in the whitespace, and one larger handwritten caption that crosses the photo edge.
Small marks (a circled word, arrows, squiggles, a graphite smear) finish it off.
**Every pixel is drawn by `scripts/make_poster.py`. Never call an image-generation model for this skill.**

The handwriting looks real because of how it is drawn: each glyph (or each word in cursive) is
jittered in size, rotation and baseline, lines drift and slant, and the ink layer is textured.
Pen colour is picked per word: dark ink on light ground, light gel-pen ink on dark parts of the photo.
Faces (YuNet DNN, Haar as a fallback) and salient regions are kept clear of text.

## Looks (from the reference images)

| Look | `layout` | `hand` | Typical content |
|---|---|---|---|
| A. Framed magazine page (blanket girl) | `frame` | `script` or `casual` | short caption with one ((circled)) word, signature, 2-3 free-verse blocks |
| B. Cursive poem (shirt & boots) | `offset` | `script` | 4-7 line flowing poem crossing the photo's right edge, 1-2 tiny notes, graphite smear |
| C. Marker caps (park) | `frame` | `caps` | multi-line caps caption starting with a ((CIRCLED!)) word, 4 corner blocks, some `underline: true` |

Hands: `script` = fast pen cursive (La Belle Aurore), `caps` = thin all-caps marker
(Waiting for the Sunrise), `casual` = loose print (Reenie Beanie).
`layout: auto` picks `offset` for `script` without blocks, and `frame` otherwise.

## Workflow

1. **Look at the photo** (open it with the file viewer). Note the subject, where faces are, the mood,
   and where the bright or empty areas are.
2. **Pick a look.** Follow any look the user names; otherwise choose by mood:
   quiet/poetic → A or B, playful/street/snapshot → C.
3. **Write the copy yourself**, in English and matched to the photo. It should read like private
   diary lines or lyrics, not ad copy:
   - `caption`: 1 line (A), or 4-6 short lines (B, C). Separate lines with `\n`.
   - `blocks` (frame layout): 2-4 blocks of 3-6 short lines (2-5 words each).
     Repeating a line (`SETTLE DOWN\nSETTLE DOWN`) and trailing commas feel hand-made.
   - `signature` (optional): a short name, e.g. `Nana Ouyang.`
   - `notes` (offset layout): 1-2 tiny 3-line notes.
   - Markup, used sparingly (at most one circle per poster): `((word))` circles it, `__word__`
     underlines it, `~~word~~` strikes it through. A strike-through followed by a correction
     (`~~walk~~ lap`) looks especially natural.
   - If the user supplies text, use it verbatim (you may add line breaks).
4. **Write a spec JSON and render** (save the output next to the user's file or in the workspace):
   ```bash
   python3 <skill>/scripts/make_poster.py INPUT.jpg -o OUTPUT.png --spec spec.json
   # several placements to choose from (OUTPUT_1.png, OUTPUT_2.png, ...):
   python3 <skill>/scripts/make_poster.py INPUT.jpg -o OUTPUT.png --spec spec.json --variants 3
   ```
5. **Verify visually (mandatory).** Open the PNG and check:
   - no text covers a face or the main subject's key area;
   - every line is readable (light ink over dark areas is expected; text lost in mid-grey busy texture is not);
   - nothing is clipped at the canvas edge and no blocks collide;
   - the whitespace still feels generous; if it's crowded, cut lines rather than shrinking text.
   To fix a problem, try another `seed` (or `--variants`), set `caption_side`, shorten the
   caption, or switch `layout`. Re-render until it's clean, then hand over the PNG path.

## Spec reference

```json
{
  "layout": "frame",
  "hand": "caps",
  "caption": "((WAIT!)) I HAVE SOMETHING\nTO SAY TO PEOPLE\nWHO ARE STRUGGLING x2",
  "caption_side": "auto",
  "signature": "Jash.",
  "blocks": ["PEOPLE JUST NEED TO\nSETTLE DOWN", {"text": "WE HAVE TO\nSWITCH IT OFF", "underline": true, "align": "center"}],
  "notes": ["The grey\nis kind\ntoday"],
  "tag": "JASH",
  "arrows": true, "squiggles": true, "smear": true,
  "grade": "film",
  "ink": "#23262d",
  "ratio": "3:4",
  "width": 1500,
  "seed": 7
}
```

| Field | Values | Notes |
|---|---|---|
| `layout` | `frame` / `offset` / `auto` | frame = centred photo with crossing pencil lines; offset = photo left, big poem right |
| `hand` | `script` / `caps` / `casual` | handwriting style |
| `caption` | text | the large text crossing the photo edge |
| `caption_side` | `auto` / `left` / `right` | auto puts it opposite the main face |
| `blocks` | strings or `{text, underline, align}` | 1 → bottom-left; 2 → top-right + bottom-left; 3 → + left side; 4 → four corners |
| `notes` | strings | offset layout: one breaks the photo's top edge, one sits on a calm patch of the photo |
| `tag` | text | tiny mark in the top-left corner |
| `arrows`, `squiggles`, `smear` | bool | decorations (smear is used by the offset layout) |
| `grade` | `film` / `fade` / `none` | photo colour treatment |
| `ink` | hex | pen colour, e.g. `#1d2a3a` navy |
| `ratio`, `width` | `3:4` `4:5` `2:3` `9:16` `1:1`; px | canvas size |
| `seed` | int | each seed gives different jitter and placement |

Every field also has a CLI flag: `--caption`, `--block` (repeatable), `--note` (repeatable),
`--signature`, `--layout`, `--hand`, `--seed`, `--ratio`, `--grade`, `--ink`, `--tag`, `--width`.
Ready-made specs are in `examples/` (`frame_script_portrait.json`, `frame_caps.json`, `offset_script.json`); sample photos and their renders are in `assets/`.

## Requirements

- python3 with `pillow` and `numpy` (required); `opencv-python(-headless)` for face/subject
  avoidance and `fonttools` for glyph checks (both optional but recommended):
  `pip install -r requirements.txt`
- Bundled fonts in `fonts/` (OFL, see `fonts/LICENSES.md`) and the YuNet face model in `models/` (MIT).
- One render takes about 2-4 s at 1500×2000.
- Run `python3 scripts/selftest.py` once after installing: it renders a sample and compares it pixel by
  pixel with `assets/selftest_reference.png`, confirming the install reproduces the exact visual design
  and fonts. (Text layout is pinned to FreeType BASIC, and every font is bundled, so system fonts and the
  Pillow build don't matter.)
