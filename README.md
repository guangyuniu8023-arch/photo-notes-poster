# photo-notes-poster

**Turn any photo into an editorial "photo + generous whitespace + handwritten notes" poster, rendered 100 % by code.**
No image-generation model is involved. Pillow, numpy and OpenCV draw everything: the paper, the
pencil frame lines, the handwriting, the circled words, the arrows and the graphite smear.

把任意照片做成「图片 + 留白 + 手写文字」的杂志感海报。全部由代码绘制，不调用生图模型。

![preview](assets/preview_all.jpg)

| Framed page · cursive | Marker caps · four corners | Offset cursive poem |
|---|---|---|
| ![](assets/preview_portrait.jpg) | ![](assets/preview_dog.jpg) | ![](assets/preview_city.jpg) |

## What it does

- **Handwriting that looks hand-made:** every glyph (or every word in cursive) is jittered in size,
  rotation and baseline, lines drift and slant, and the ink is textured. You get a pen cursive
  (La Belle Aurore), a thin marker all-caps (Waiting for the Sunrise) and a loose print (Reenie Beanie).
- **Inline marks:** `((word))` circles a word, `__word__` underlines it, `~~word~~` strikes it through.
- **Smart placement:** the YuNet face detector and a saliency map keep text off faces and subjects.
  The caption is placed where it reads best, crossing the photo edge as in magazine layouts.
- **Adaptive pen:** dark ink on light ground, white gel-pen ink on dark parts of the photo, chosen per
  word. A light word that runs onto paper turns dark automatically.
- **Two layouts:** `frame` (centred photo, crossing pencil lines, up to 4 corner blocks) and
  `offset` (photo on the left, a big poem flowing over its right edge, tiny notes, graphite smear).

## Install

This repo is the skill itself (`SKILL.md` sits at the root). Clone it into your agent's skills folder:

```bash
# Claude Code (personal skills)
git clone https://github.com/guangyuniu8023-arch/photo-notes-poster ~/.claude/skills/photo-notes-poster
# or per project, for Antigravity / Claude Code / Codex style agents
git clone https://github.com/guangyuniu8023-arch/photo-notes-poster .agents/skills/photo-notes-poster

pip install -r photo-notes-poster/requirements.txt   # pillow, numpy, opencv-python-headless, fonttools
```

### Make sure you get the identical look

All fonts and the face model are **bundled** in the repo, and text layout is pinned to FreeType's
BASIC engine. The output therefore doesn't depend on which fonts your system has or on how Pillow
was built. Check your install with:

```bash
python3 scripts/selftest.py
```

It checks the dependencies and the bundled fonts, renders a sample, and compares it pixel by pixel
with `assets/selftest_reference.png`. Expect `RESULT: PASS`.

## Use

Ask your agent, for example: *"Turn this photo into the whitespace + handwritten notes poster"*, or
*「把这张图做成留白+手写字的效果」*. The agent looks at the photo, writes matching English copy,
renders the poster, checks it visually and hands you the PNG.

Or run it directly:

```bash
python3 scripts/make_poster.py photo.jpg -o poster.png --spec examples/frame_caps.json
python3 scripts/make_poster.py photo.jpg -o poster.png --hand script --layout offset \
  --caption "The city that I have not\nlived in\nis just a window," --note "The grey\nis kind\ntoday"
python3 scripts/make_poster.py photo.jpg -o poster.png --spec spec.json --variants 3   # 3 placements
```

All spec fields (layout, hand, caption, blocks, notes, signature, ink colour, photo grade, ratio,
seed, …) are documented in [SKILL.md](SKILL.md). Ready-made specs are in [`examples/`](examples).

## Repository layout

```
SKILL.md                    agent instructions + full spec reference
scripts/make_poster.py      the renderer (single file)
scripts/selftest.py         checks that an install reproduces the reference look
fonts/                      bundled handwriting fonts (SIL OFL 1.1) + licenses/
models/                     YuNet face detector (MIT, from opencv_zoo)
examples/                   spec JSONs used for the previews
assets/                     sample photos, previews, self-test reference image
```

## Credits & licenses

- Code: MIT (see `LICENSE`).
- Fonts: La Belle Aurore, Dawning of a New Day, Waiting for the Sunrise, Reenie Beanie and
  Nothing You Could Do, all SIL Open Font License 1.1 (texts in `fonts/licenses/`).
- YuNet face detection model: MIT, from [opencv_zoo](https://github.com/opencv/opencv_zoo).
- The sample photos in `assets/samples/` belong to their respective owners and are included only
  to demonstrate the effect.
