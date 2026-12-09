#!/usr/bin/env python3
"""
photo-notes-poster — turn any photo into a "photo + whitespace + handwritten notes" editorial poster.

Pure code rendering (Pillow + numpy, optional OpenCV for face avoidance). No generative image model.

Usage:
  python3 make_poster.py photo.jpg -o out.png --spec spec.json
  python3 make_poster.py photo.jpg -o out.png --hand caps --caption "((WAIT!)) I HAVE SOMETHING\\nTO SAY" --block "LINE ONE\\nLINE TWO"
  python3 make_poster.py photo.jpg -o out.png --spec spec.json --variants 4      # out_1.png ... out_4.png

Spec JSON (every field optional):
{
  "layout": "frame" | "offset" | "auto",
  "hand": "script" | "caps" | "casual",
  "caption": "big text crossing the photo edge (\\n for line breaks)",
  "signature": "Nana Ouyang.",
  "blocks": ["corner block 1", {"text": "block 2", "underline": true, "align": "center"}],
  "notes": ["tiny note near the photo"],
  "tag": "JASH",
  "arrows": true, "squiggles": true, "smear": null,
  "ratio": "3:4", "width": 1500, "seed": 7,
  "ink": "#23262d", "grade": "film" | "none" | "fade",
  "caption_side": "auto" | "left" | "right"
}
Inline markup inside any text: ((word)) circles it, __word__ underlines it, ~~word~~ strikes it through.
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageChops, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = os.path.normpath(os.path.join(HERE, "..", "fonts"))
SS = 2  # supersampling for ink strokes / glyphs

FONT_FILES = {
    "en_script": ["LaBelleAurore.ttf", "DawningofaNewDay.ttf"],
    "en_fine": ["DawningofaNewDay.ttf", "LaBelleAurore.ttf"],
    "en_caps": ["WaitingfortheSunrise.ttf", "ReenieBeanie.ttf"],
    "en_casual": ["ReenieBeanie.ttf", "NothingYouCouldDo.ttf"],
}

# per hand-style typography (sizes are fractions of canvas width)
STYLES = {
    "script": dict(caption=("en_script", 0.050), block=("en_script", 0.027), note=("en_fine", 0.021),
                   sign=("en_script", 0.026), mode="word", lh=1.30, cap_lh=1.18, upper=False,
                   rot=2.0, scale=0.04, jit=0.03),
    "caps": dict(caption=("en_caps", 0.041), block=("en_caps", 0.039), note=("en_caps", 0.026),
                 sign=("en_casual", 0.032), mode="glyph", lh=1.42, cap_lh=1.42, upper=True,
                 rot=3.0, scale=0.07, jit=0.05),
    "casual": dict(caption=("en_casual", 0.052), block=("en_casual", 0.036), note=("en_casual", 0.027),
                   sign=("en_script", 0.026), mode="glyph", lh=1.25, cap_lh=1.18, upper=False,
                   rot=2.5, scale=0.06, jit=0.04),
}

# last-resort fonts for characters the handwriting fonts lack (accents, symbols, emoji-free text)
FONT_FILES["fallback"] = ["NothingYouCouldDo.ttf", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
                          "/Library/Fonts/Arial Unicode.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                          "C:/Windows/Fonts/arial.ttf"]

RATIOS = {"3:4": 4 / 3, "4:5": 5 / 4, "2:3": 3 / 2, "9:16": 16 / 9, "1:1": 1.0}

_font_cache = {}
_cmap_cache = {}


# ----------------------------------------------------------------------------- utils
_valid_cache = {}


def _font_ok(p):
    if p not in _valid_cache:
        ok = os.path.exists(p) and os.path.getsize(p) > 10000
        if ok:
            try:
                from fontTools.ttLib import TTFont
                TTFont(p, fontNumber=0).getBestCmap()
            except ImportError:
                pass
            except Exception:
                ok = False  # truncated / corrupt file
        _valid_cache[p] = ok
    return _valid_cache[p]


def font_path(key):
    for f in FONT_FILES[key]:
        p = f if os.path.isabs(f) else os.path.join(FONT_DIR, f)
        if _font_ok(p):
            return p
    raise FileNotFoundError(f"no usable font for {key} in {FONT_DIR}")


def fblur(a, sigma):
    """gaussian blur for float32 2-D arrays"""
    a = np.asarray(a, np.float32)
    try:
        import cv2
        return cv2.GaussianBlur(a, (0, 0), sigma)
    except ImportError:
        pass
    try:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(a, sigma)
    except ImportError:
        lo, hi = float(a.min()), float(a.max())
        im = Image.fromarray(((a - lo) / (hi - lo + 1e-9) * 255).astype(np.uint8))
        return np.asarray(im.filter(ImageFilter.GaussianBlur(sigma))).astype(np.float32) / 255 * (hi - lo) + lo


def get_font(path, px):
    k = (path, int(px))
    if k not in _font_cache:
        # always use FreeType's BASIC layout so text renders identically whether or not
        # this Pillow build ships libraqm (otherwise kerning / glyph advances can differ per machine)
        _font_cache[k] = ImageFont.truetype(path, max(int(px), 4), layout_engine=ImageFont.Layout.BASIC)
    return _font_cache[k]


def has_glyph(path, ch):
    if path not in _cmap_cache:
        try:
            from fontTools.ttLib import TTFont
            _cmap_cache[path] = set(TTFont(path, fontNumber=0, lazy=True).getBestCmap().keys())
        except Exception:
            _cmap_cache[path] = None
    cm = _cmap_cache[path]
    return True if cm is None else (ord(ch) in cm or ch.isspace())


def is_cjk(s):
    return any("\u3000" <= c <= "\u9fff" or "\uff00" <= c <= "\uffef" for c in s)


def smooth_noise(n, rng, sigma=8.0):
    n = int(max(n, 2))
    sigma = max(float(sigma), 0.5)
    pad = int(3 * sigma) + 1
    x = rng.standard_normal(n + 2 * pad)
    k = np.exp(-0.5 * (np.arange(-pad, pad + 1) / sigma) ** 2)
    k /= k.sum()
    y = np.convolve(x, k, mode="same")[pad:pad + n]
    s = y.std()
    return y / s if s > 1e-9 else y


def hex2rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


def rect_overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0)


def inflate(r, d):
    return (r[0] - d, r[1] - d, r[2] + d, r[3] + d)


MARK = re.compile(r"\(\((.+?)\)\)|__(.+?)__|~~(.+?)~~")


def parse_markup(s):
    out, pos = [], 0
    for m in MARK.finditer(s):
        if m.start() > pos:
            out.append((s[pos:m.start()], None))
        if m.group(1) is not None:
            out.append((m.group(1), "circle"))
        elif m.group(2) is not None:
            out.append((m.group(2), "underline"))
        else:
            out.append((m.group(3), "strike"))
        pos = m.end()
    if pos < len(s):
        out.append((s[pos:], None))
    return out


def strip_markup(s):
    return "".join(t for t, _ in parse_markup(s))


# ----------------------------------------------------------------------------- ink engine
class Ink:
    """Supersampled grayscale coverage layers; composited at the end."""

    def __init__(self, W, H):
        self.W, self.H = W, H
        self.layers = {}

    def layer(self, name):
        if name not in self.layers:
            self.layers[name] = Image.new("L", (self.W * SS, self.H * SS), 0)
        return self.layers[name]

    def paste_max(self, name, im, x, y):
        L = self.layer(name)
        x, y = int(round(x)), int(round(y))
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + im.width, L.width), min(y + im.height, L.height)
        if x1 <= x0 or y1 <= y0:
            return
        src = im.crop((x0 - x, y0 - y, x1 - x, y1 - y))
        dst = L.crop((x0, y0, x1, y1))
        L.paste(ImageChops.lighter(dst, src), (x0, y0))

    def stroke(self, pts, width, rng, alpha=0.95, name="ink", taper=0.08, pressure=0.35):
        P = np.asarray(pts, np.float64) * SS
        if len(P) < 2:
            return
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        cum = np.concatenate([[0], np.cumsum(seg)])
        total = cum[-1]
        if total < 1:
            return
        m = max(int(total / 0.7), 3)
        s = np.linspace(0, total, m)
        X, Y = np.interp(s, cum, P[:, 0]), np.interp(s, cum, P[:, 1])
        w = width * SS * (1 + pressure * 0.45 * smooth_noise(m, rng, m / 8 + 1))
        if taper > 0:
            tt = s / total
            f = np.clip(np.minimum(tt, 1 - tt) / taper, 0, 1)
            w *= 0.35 + 0.65 * np.sqrt(f)
        w = np.clip(w, 0.55 * SS, None)
        val = np.clip(255 * alpha * (0.88 + 0.12 * smooth_noise(m, rng, m / 20 + 1)), 30, 255)
        pad = int(w.max()) + 3
        bx0, by0 = int(X.min()) - pad, int(Y.min()) - pad
        bx1, by1 = int(X.max()) + pad, int(Y.max()) + pad
        im = Image.new("L", (bx1 - bx0, by1 - by0), 0)
        d = ImageDraw.Draw(im)
        for x, y, ww, v in zip(X - bx0, Y - by0, w, val):
            r = ww / 2
            d.ellipse((x - r, y - r, x + r, y + r), fill=int(v))
        self.paste_max(name, im, bx0, by0)


def wobble_line(p0, p1, rng, amp=1.0, bow=0.0, step=2.0):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    v = p1 - p0
    L = np.linalg.norm(v)
    n = max(int(L / step), 6)
    t = np.linspace(0, 1, n)
    pts = p0[None] + v[None] * t[:, None]
    nrm = np.array([-v[1], v[0]]) / max(L, 1e-6)
    off = smooth_noise(n, rng, n / 10) * amp + smooth_noise(n, rng, 2.5) * amp * 0.22 + bow * np.sin(np.pi * t)
    return pts + nrm[None] * off[:, None]


def bezier_curve(ctrl, n=60):
    ctrl = [np.asarray(c, float) for c in ctrl]
    t = np.linspace(0, 1, n)
    k = len(ctrl) - 1
    out = np.zeros((n, 2))
    for i, c in enumerate(ctrl):
        b = math.comb(k, i) * t ** i * (1 - t) ** (k - i)
        out += b[:, None] * c[None]
    return out


# ----------------------------------------------------------------------------- handwriting
class Writer:
    def __init__(self, ctx):
        self.ctx = ctx
        self.ink = ctx.ink

    def _render(self, text, path, px):
        f = get_font(path, px)
        l, t, r, b = f.getbbox(text, anchor="ls")
        pad = 6
        im = Image.new("L", (r - l + 2 * pad, b - t + 2 * pad), 0)
        ImageDraw.Draw(im).text((pad - l, pad - t), text, font=f, fill=255, anchor="ls")
        return im, (pad - l, pad - t), f.getlength(text)

    def _place(self, im, origin, ang, x, y, layer):
        """paste glyph image `im` whose baseline-origin is `origin`, rotated by ang (deg, CCW), at (x,y) final coords"""
        if abs(ang) > 0.05:
            cx, cy = im.width / 2, im.height / 2
            dx, dy = origin[0] - cx, origin[1] - cy
            im = im.rotate(ang, resample=Image.BICUBIC, expand=True)
            th = math.radians(ang)
            ndx = dx * math.cos(th) + dy * math.sin(th)
            ndy = -dx * math.sin(th) + dy * math.cos(th)
            ox, oy = im.width / 2 + ndx, im.height / 2 + ndy
        else:
            ox, oy = origin
        self.ink.paste_max(layer, im, x * SS - ox, y * SS - oy)

    def measure(self, text, font_key, size, upper=False):
        if upper:
            text = text.upper()
        path = font_path(font_key)
        f = get_font(path, size * SS)
        fb = None
        w = 0.0
        for ch in text:
            if has_glyph(path, ch):
                w += f.getlength(ch)
            else:
                fb = fb or get_font(font_path("fallback"), size * SS)
                w += fb.getlength(ch)
        return w / SS

    def line(self, x, y, markup, font_key, size, st, rng, layer="ink", slant=0.0, deco_scale=1.0):
        """Write one line. (x,y) = left baseline. Returns bbox (x0,y0,x1,y1)."""
        path = font_path(font_key)
        fb_path = font_path("fallback") if not all(has_glyph(path, c) for c in strip_markup(markup)) else path
        upper = st.get("upper", False)
        mode = st.get("mode", "glyph")
        rot, scl, jit = st.get("rot", 3), st.get("scale", 0.06), st.get("jit", 0.04)
        phi = slant + rng.normal(0, 0.7)
        cs, sn = math.cos(math.radians(phi)), math.sin(math.radians(phi))
        wave_a, wave_p, wave_ph = size * 0.05, size * rng.uniform(5, 9), rng.uniform(0, 6.28)
        s = 0.0  # arc position along baseline
        boxes = []
        all_box = [1e9, 1e9, -1e9, -1e9]

        def pos(sv, dy=0.0):
            yy = dy + wave_a * math.sin(sv / wave_p + wave_ph)
            return x + sv * cs + yy * sn, y - sv * sn + yy * cs

        for seg_text, deco in parse_markup(markup):
            if upper:
                seg_text = seg_text.upper()
            seg_start = s
            units = re.split(r"(\s+)", seg_text) if mode == "word" else list(seg_text)
            cur_layer = layer
            prev_space = True
            for ui, u in enumerate(units):
                if not u:
                    continue
                if u.isspace():
                    f = get_font(path, size * SS)
                    s += f.getlength(" ") / SS * len(u) * rng.uniform(0.9, 1.25)
                    prev_space = True
                    continue
                # choose pen colour per word (latin) or per glyph (CJK) from what is underneath
                if is_cjk(u) or prev_space:
                    word = u
                    if not is_cjk(u) and mode != "word":
                        j = ui + 1
                        while j < len(units) and not units[j].isspace() and not is_cjk(units[j]):
                            word += units[j]
                            j += 1
                    wl = self.measure(word, font_key, size)
                    a0, a1 = pos(s, -size * 0.6), pos(s + wl, size * 0.1)
                    cur_layer = self.pick((min(a0[0], a1[0]), min(a0[1], a1[1]), max(a0[0], a1[0]), max(a0[1], a1[1])), layer)
                prev_space = False
                pieces = [u]
                if mode == "word" and not all(has_glyph(path, c) for c in u):
                    pieces = list(u)
                for pc in pieces:
                    p = path if all(has_glyph(path, c) for c in pc) else fb_path
                    k = 1 + rng.normal(0, scl) if len(pc) == 1 else 1 + rng.normal(0, scl * 0.4)
                    px = size * SS * max(k, 0.8)
                    im, origin, adv = self._render(pc, p, px)
                    dy = rng.normal(0, jit) * size
                    ang = phi + rng.normal(0, rot if len(pc) == 1 else rot * 0.4)
                    gx, gy = pos(s, dy)
                    self._place(im, origin, ang, gx, gy, cur_layer)
                    s += adv / SS * rng.uniform(0.97, 1.05) + (size * 0.02 if p != path or is_cjk(pc) else 0)
            # segment bbox (in unrotated baseline frame then mapped)
            asc, desc = size * (0.72 if not upper else 0.70), size * 0.18
            corners = [pos(seg_start, -asc), pos(s, -asc), pos(seg_start, desc), pos(s, desc)]
            xs, ys = [c[0] for c in corners], [c[1] for c in corners]
            bb = (min(xs), min(ys), max(xs), max(ys))
            for i in range(4):
                all_box[i] = min(all_box[i], bb[i]) if i < 2 else max(all_box[i], bb[i])
            if deco:
                self.decorate(deco, seg_start, s, asc, desc, pos, size, rng, layer, deco_scale)
        return tuple(all_box), s

    def pick(self, rect, layer):
        """'ink' = auto: dark pen on light ground, light gel pen on dark ground."""
        if layer != "ink":
            return layer
        ctx = self.ctx
        if ctx.prect is None:
            return "ink"
        sub, frac = ctx._sub(ctx.photo_lum, rect)
        # words that sit mostly on paper must stay dark; switch to light ink only on clearly dark photo areas
        if sub is None or sub.size == 0 or frac < 0.35:
            return "ink"
        return "ink_light" if float(sub.mean()) < 0.43 else "ink"

    def decorate(self, deco, s0, s1, asc, desc, pos, size, rng, layer, k=1.0):
        lw = max(1.3, size * 0.045) * k
        c0, c1 = pos(s0, -asc), pos(s1, desc)
        layer = self.pick((min(c0[0], c1[0]), min(c0[1], c1[1]), max(c0[0], c1[0]), max(c0[1], c1[1])), layer)
        if deco == "underline":
            a = pos(s0 - size * 0.15, desc + size * 0.12)
            b = pos(s1 + size * rng.uniform(0.1, 0.5), desc + size * rng.uniform(0.08, 0.2))
            self.ink.stroke(wobble_line(a, b, rng, amp=size * 0.02, bow=size * 0.04), lw, rng, name=layer)
        elif deco == "strike":
            a = pos(s0 - size * 0.05, -asc * 0.38)
            b = pos(s1 + size * 0.05, -asc * 0.32)
            self.ink.stroke(wobble_line(a, b, rng, amp=size * 0.02), lw, rng, name=layer)
        elif deco == "circle":
            c0, c1 = pos(s0, -asc * 0.5 + desc * 0.5), pos(s1, -asc * 0.5 + desc * 0.5)
            cx, cy = (c0[0] + c1[0]) / 2, (c0[1] + c1[1]) / 2
            rx = abs(s1 - s0) / 2 + size * 0.28
            ry = (asc + desc) / 2 + size * 0.22
            n = 120
            a0 = rng.uniform(math.pi * 0.6, math.pi * 1.1)
            t = np.linspace(a0, a0 + 2 * math.pi * rng.uniform(1.05, 1.15), n)
            grow = np.linspace(1.0, rng.uniform(1.06, 1.14), n)
            wob = 1 + 0.035 * smooth_noise(n, rng, 10)
            tilt = math.radians(rng.uniform(-6, 6))
            ex, ey = rx * np.cos(t) * grow * wob, ry * np.sin(t) * grow * wob
            X = cx + ex * math.cos(tilt) - ey * math.sin(tilt)
            Y = cy + ex * math.sin(tilt) + ey * math.cos(tilt)
            self.ink.stroke(np.stack([X, Y], 1), lw * 0.9, rng, name=layer, taper=0.05)

    def block(self, lines, x, y_top, font_key, size, st, rng, lh=None, align="left", width=None,
              underline=False, layer="ink", slant=0.0):
        """lines: markup strings (already wrapped). Returns bbox."""
        lh = lh or st["lh"]
        widths = [self.measure(strip_markup(l), font_key, size, st.get("upper")) for l in lines]
        width = width or (max(widths) if widths else 0)
        bb = [1e9, 1e9, -1e9, -1e9]
        y = y_top + size * 0.78
        self.last_line_boxes = []
        for l, w in zip(lines, widths):
            if l.strip():
                if align == "right":
                    lx = x + width - w
                elif align == "center":
                    lx = x + (width - w) / 2
                else:
                    lx = x
                lx += rng.normal(0, size * 0.12)
                mk = f"__{l}__" if underline and "__" not in l else l
                b, _ = self.line(lx, y, mk, font_key, size, st, rng, layer=layer, slant=slant)
                self.last_line_boxes.append(b)
                bb = [min(bb[0], b[0]), min(bb[1], b[1]), max(bb[2], b[2]), max(bb[3], b[3])]
            y += size * lh
        return tuple(bb)


def wrap_text(text, writer, font_key, size, max_w, upper=False):
    out = []
    for para in text.split("\n"):
        if not para.strip():
            out.append("")
            continue
        if writer.measure(strip_markup(para), font_key, size, upper) <= max_w:
            out.append(para)
            continue
        # tokenize keeping markup units intact
        units = []
        pos = 0
        for m in MARK.finditer(para):
            units += _split_units(para[pos:m.start()])
            units.append(m.group(0))
            pos = m.end()
        units += _split_units(para[pos:])
        cur = ""
        for u in units:
            trial = cur + u
            if cur and writer.measure(strip_markup(trial), font_key, size, upper) > max_w:
                out.append(cur.rstrip())
                cur = u.lstrip()
            else:
                cur = trial
        if cur.strip():
            out.append(cur.rstrip())
    return out


def _split_units(s):
    units = []
    for tok in re.findall(r"\s+|[A-Za-z0-9'’\-.,!?;:]+|.", s):
        units.append(tok)
    # merge leading spaces into the following unit
    merged = []
    for u in units:
        if merged and merged[-1].isspace():
            merged[-1] += u
        else:
            merged.append(u)
    return merged


def fit_block(text, writer, font_key, size, max_w, max_h, lh, upper=False, min_scale=0.6):
    # if the author broke lines explicitly, first try shrinking the type instead of re-wrapping
    if "\n" in text.strip():
        s = size
        raw = text.split("\n")
        while s >= size * max(min_scale, 0.72):
            w = max(writer.measure(strip_markup(l), font_key, s, upper) for l in raw)
            h = (len(raw) - 1) * s * lh + s
            if w <= max_w and h <= max_h:
                return raw, s, w, h
            s *= 0.95
    s = size
    while True:
        lines = wrap_text(text, writer, font_key, s, max_w, upper)
        h = (len(lines) - 1) * s * lh + s
        w = max([writer.measure(strip_markup(l), font_key, s, upper) for l in lines] or [0])
        if (h <= max_h and w <= max_w) or s <= size * min_scale:
            return lines, s, w, h
        s *= 0.93


# ----------------------------------------------------------------------------- image helpers
def make_paper(W, H, rng, color=(248, 247, 243)):
    base = np.ones((H, W, 3), np.float32) * np.array(color, np.float32)
    low = rng.standard_normal((H // 90 + 3, W // 90 + 3)).astype(np.float32)
    low = np.asarray(Image.fromarray(low).resize((W, H), Image.BICUBIC))
    fine = rng.standard_normal((H, W)).astype(np.float32)
    fine = fblur(fine, 0.6)
    fine /= fine.std() + 1e-6
    base += (low * 0.8 + fine * 1.8)[..., None]
    # very soft vignette
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - W / 2) / (W * 0.75)) ** 2 + ((yy - H / 2) / (H * 0.75)) ** 2)
    base *= (1 - 0.03 * np.clip(r, 0, 1) ** 2)[..., None]
    return base


def grade_photo(img, mode, rng):
    a = np.asarray(img.convert("RGB")).astype(np.float32) / 255.0
    if mode in ("film", "fade"):
        lum = (a * np.array([0.299, 0.587, 0.114])).sum(2, keepdims=True)
        sat = 0.86 if mode == "film" else 0.72
        a = lum + (a - lum) * sat
        lift, top = (0.055, 0.955) if mode == "film" else (0.10, 0.94)
        a = lift + a * (top - lift)
        a[..., 0] *= 1.012
        a[..., 2] *= 0.985
        g = rng.standard_normal(a.shape[:2]).astype(np.float32)
        g = fblur(g, 0.7)
        g /= g.std() + 1e-6
        a += (g * 0.013)[..., None]
    return Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8))


def detect_faces(img):
    try:
        import cv2
    except Exception:
        return []
    rgb = np.asarray(img.convert("RGB"))
    scale = 900 / max(rgb.shape[:2])
    small = cv2.resize(rgb, None, fx=scale, fy=scale) if scale < 1 else rgb
    sc = scale if scale < 1 else 1.0
    found = []
    # 1) YuNet DNN detector (robust to tilt / partial occlusion), bundled model
    model = os.path.normpath(os.path.join(HERE, "..", "models", "face_detection_yunet_2023mar.onnx"))
    if os.path.exists(model) and hasattr(cv2, "FaceDetectorYN"):
        try:
            bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
            det = cv2.FaceDetectorYN.create(model, "", (bgr.shape[1], bgr.shape[0]), 0.6, 0.3, 50)
            _, res = det.detect(bgr)
            for row in (res if res is not None else []):
                x, y, w, h = row[:4]
                found.append((x / sc, y / sc, (x + w) / sc, (y + h) / sc))
        except Exception:
            found = []
    # 2) Haar cascade fallback
    if not found:
        gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY))
        for name in ("haarcascade_frontalface_default.xml", "haarcascade_profileface.xml"):
            casc = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, name))
            m = min(gray.shape) // 10
            res = casc.detectMultiScale(gray, 1.08, 6, minSize=(m, m))
            for (x, y, w, h) in (res if len(res) else []):
                found.append((x / sc, y / sc, (x + w) / sc, (y + h) / sc))
    # dedupe
    out = []
    for f in sorted(found, key=lambda r: -(r[2] - r[0])):
        if all(rect_overlap(f, o) < 0.3 * (f[2] - f[0]) * (f[3] - f[1]) for o in out):
            out.append(f)
    return out[:4]


def saliency_map(lum):
    """spectral-residual saliency (Hou & Zhang 2007), returns 0..1 map same size as lum"""
    h, w = lum.shape
    sw = 96
    sh = max(int(round(sw * h / w)), 8)
    small = np.asarray(Image.fromarray((lum * 255).astype(np.uint8)).resize((sw, sh), Image.BILINEAR)).astype(np.float32) / 255
    F = np.fft.fft2(small)
    A = np.log(np.abs(F) + 1e-6)
    P = np.angle(F)
    k = np.ones((3, 3), np.float32) / 9
    Ap = np.pad(A, 1, mode="edge")
    Ab = sum(Ap[i:i + sh, j:j + sw] * k[i, j] for i in range(3) for j in range(3))
    S = np.abs(np.fft.ifft2(np.exp((A - Ab) + 1j * P))) ** 2
    S = fblur(S.astype(np.float32), 3.0)
    S = (S - S.min()) / (np.ptp(S) + 1e-9)
    S = np.asarray(Image.fromarray((S * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)).astype(np.float32) / 255
    return S


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


# ----------------------------------------------------------------------------- composition context
class Ctx:
    def __init__(self, photo, spec):
        self.spec = spec
        self.W = int(spec.get("width", 1500))
        self.H = int(round(self.W * RATIOS.get(spec.get("ratio", "3:4"), 4 / 3)))
        self.rng = np.random.default_rng(int(spec.get("seed", 7)))
        self.ink = Ink(self.W, self.H)
        self.writer = Writer(self)
        self.photo = ImageOps.exif_transpose(photo).convert("RGB")
        self.occupied = []
        self.faces = []
        self.prect = None
        self.lum = None

    # --- photo placement
    def place_photo(self, box):
        px, py, pw, ph = [int(round(v)) for v in box]
        self.prect = (px, py, px + pw, py + ph)
        im = self.photo
        a_img, a_box = im.width / im.height, pw / ph
        if abs(a_img - a_box) > 0.01:  # center-crop to box aspect
            if a_img > a_box:
                nw = int(im.height * a_box)
                x0 = (im.width - nw) // 2
                im = im.crop((x0, 0, x0 + nw, im.height))
            else:
                nh = int(im.width / a_box)
                y0 = int((im.height - nh) * 0.35)
                im = im.crop((0, y0, im.width, y0 + nh))
        fs = detect_faces(im)
        sx, sy = pw / im.width, ph / im.height
        self.faces = [(px + f[0] * sx, py + f[1] * sy, px + f[2] * sx, py + f[3] * sy) for f in fs]
        im = im.resize((pw, ph), Image.LANCZOS)
        self.photo_placed = grade_photo(im, self.spec.get("grade", "film"), self.rng)
        lum = np.asarray(self.photo_placed.convert("L")).astype(np.float32) / 255
        self.photo_lum = fblur(lum, 1.5)
        # "busyness" (edge density) - text over busy texture is hard to read
        gy, gx = np.gradient(fblur(lum, 1.0))
        busy = fblur(np.sqrt(gx * gx + gy * gy), max(pw, ph) * 0.012)
        self.photo_busy = np.clip(busy / 0.02, 0, 1)
        self.photo_sal = saliency_map(lum)
        for f in self.faces:  # faces are the most salient thing there is
            fx0, fy0, fx1, fy1 = [int(v) for v in inflate(f, (f[2] - f[0]) * 0.3)]
            self.photo_sal[max(fy0 - py, 0):max(fy1 - py, 0), max(fx0 - px, 0):max(fx1 - px, 0)] = 1.0

    def salient(self, r):
        if self.prect is None:
            return 0.0
        sub, frac = self._sub(self.photo_sal, r)
        return 0.0 if sub is None or sub.size == 0 else float(sub.mean()) * frac

    def _sub(self, arr, r):
        x0, y0 = max(r[0], self.prect[0]), max(r[1], self.prect[1])
        x1, y1 = min(r[2], self.prect[2]), min(r[3], self.prect[3])
        if x1 - x0 < 1 or y1 - y0 < 1:
            return None, 0.0
        sub = arr[int(y0 - self.prect[1]):int(y1 - self.prect[1]), int(x0 - self.prect[0]):int(x1 - self.prect[0])]
        frac = (x1 - x0) * (y1 - y0) / max((r[2] - r[0]) * (r[3] - r[1]), 1)
        return sub, frac

    def mean_lum(self, r):
        """mean ground luminance (paper counts as bright) under rect r"""
        if self.prect is None:
            return 0.96
        sub, frac = self._sub(self.photo_lum, r)
        if sub is None or sub.size == 0:
            return 0.96
        return float(sub.mean()) * frac + 0.96 * (1 - frac)

    def legibility(self, r):
        """how readable text inside r will be (>0 good). returns (score, photo_fraction)"""
        if self.prect is None:
            return 0.45, 0.0
        sub, frac = self._sub(self.photo_lum, r)
        if sub is None or sub.size == 0:
            return 0.45, 0.0
        bsub, _ = self._sub(self.photo_busy, r)
        p20, p80 = np.percentile(sub, [20, 80])
        dark_pen = p20 - 0.55        # dark ink needs a bright, even ground
        light_pen = 0.36 - p80       # light ink needs a dark, even ground
        leg = max(dark_pen, light_pen) - float(bsub.mean()) * 0.35
        return leg * frac + 0.12 * (1 - frac), frac

    def photo_box_for(self, max_w, max_h, crop_limits=(0.62, 1.6)):
        a = self.photo.width / self.photo.height
        a = min(max(a, crop_limits[0]), crop_limits[1])
        pw = min(max_w, max_h * a)
        return pw, pw / a

    def face_hit(self, r):
        return sum(rect_overlap(r, (f[0] - (f[2] - f[0]) * 0.3, f[1] - (f[3] - f[1]) * 0.45,
                                    f[2] + (f[2] - f[0]) * 0.3, f[3] + (f[3] - f[1]) * 0.25)) for f in self.faces)

    def free(self, r, pad=0):
        return all(rect_overlap(inflate(r, pad), o) == 0 for o in self.occupied)

    # --- final compositing
    def render(self):
        W, H = self.W, self.H
        base = make_paper(W, H, self.rng)
        if self.prect is not None:
            x0, y0, x1, y1 = self.prect
            ph = np.asarray(self.photo_placed).astype(np.float32)
            paper_grain = base[y0:y1, x0:x1] / base[y0:y1, x0:x1].mean()
            base[y0:y1, x0:x1] = ph * (0.92 + 0.08 * paper_grain)
        ink_rgb = hex2rgb(self.spec.get("ink", "#23262d"))
        light_rgb = np.array([244, 242, 236], np.float32)
        grain = self.rng.random((H, W)).astype(np.float32)
        grain = fblur(grain, 0.8)
        grain = (grain - grain.min()) / (np.ptp(grain) + 1e-6)

        def cov(name, blur=0.35):
            if name not in self.ink.layers:
                return None
            m = self.ink.layers[name].resize((W, H), Image.LANCZOS).filter(ImageFilter.GaussianBlur(blur))
            return np.asarray(m).astype(np.float32)[..., None] / 255

        # graphite smear
        g = cov("graphite", 0.6)
        if g is not None:
            gc = np.array([118, 120, 124], np.float32)
            a = g * (0.75 + 0.25 * grain[..., None])
            base = base * (1 - a * (1 - gc / 255))
        # pencil frame lines (always dark, slightly grey)
        p = cov("pencil", 0.45)
        if p is not None:
            pc = np.array([60, 61, 64], np.float32)
            a = p * 0.88 * (0.78 + 0.22 * grain[..., None])
            base = base * (1 - a * (1 - pc / 255))
        # pen ink: dark ink multiplies, light (gel pen) ink covers.
        # light ink only exists on the photo - wherever a light word runs onto paper it turns dark.
        kd = cov("ink", 0.35)
        kl = cov("ink_light", 0.35)
        inside = np.zeros((H, W, 1), np.float32)
        if self.prect is not None:
            x0, y0, x1, y1 = self.prect
            inside[y0:y1, x0:x1] = 1.0
            # within the photo, any light stroke that crosses onto a bright patch also turns dark
            loc = fblur(base.mean(2) / 255.0, W * 0.004)
            inside *= (1 - smoothstep(0.50, 0.62, loc))[..., None]
        if kl is not None:
            kd = (kd if kd is not None else 0) + kl * (1 - inside)
            kl = kl * inside
        if kd is not None:
            a = np.clip(kd, 0, 1) * 0.94 * (0.85 + 0.15 * grain[..., None])
            base = base * (1 - a * (1 - ink_rgb / 255))
        if kl is not None:
            a = kl * 0.93 * (0.85 + 0.15 * grain[..., None])
            base = base * (1 - a) + light_rgb * a
        return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))


# ----------------------------------------------------------------------------- decorations
def draw_arrow(ctx, tip, direction, length, rng, layer="ink"):
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    tip = np.asarray(tip, float)
    start = tip - d * length
    nrm = np.array([-d[1], d[0]]) * length * rng.uniform(0.15, 0.3) * rng.choice([-1, 1])
    mid = (start + tip) / 2 + nrm
    curve = bezier_curve([start, mid, tip], 40)
    lw = max(1.6, ctx.W * 0.0014)
    xs, ys = curve[:, 0], curve[:, 1]
    layer = ctx.writer.pick((xs.min(), ys.min(), xs.max(), ys.max()), layer)
    ctx.ink.stroke(curve, lw, rng, name=layer)
    end_dir = curve[-1] - curve[-5]
    end_dir /= np.linalg.norm(end_dir)
    hl = length * 0.32
    for sgn in (1, -1):
        ang = math.radians(150 * sgn + rng.normal(0, 8))
        rd = np.array([end_dir[0] * math.cos(ang) - end_dir[1] * math.sin(ang),
                       end_dir[0] * math.sin(ang) + end_dir[1] * math.cos(ang)])
        ctx.ink.stroke(wobble_line(tip, tip + rd * hl * rng.uniform(0.8, 1.1), rng, amp=0.4), lw, rng, name=layer)


def draw_squiggle(ctx, c, size, rng, layer="ink"):
    c = np.asarray(c, float)
    kind = rng.choice(["hook", "hook", "star"])
    lw = max(1.6, ctx.W * 0.0014)
    if kind == "hook":  # like the little "ʃ" marks
        pts = [c + np.array([size * 0.45, -size * 0.5]), c + np.array([size * 0.05, -size * 0.35]),
               c + np.array([-size * 0.2, size * 0.1]), c + np.array([size * 0.25, size * 0.0]),
               c + np.array([size * 0.1, size * 0.45]), c + np.array([-size * 0.45, size * 0.5])]
        ctx.ink.stroke(bezier_curve(pts, 80), lw, rng, name=layer)
    else:
        for k in range(3):
            a = math.radians(k * 60 + rng.normal(0, 8))
            v = np.array([math.cos(a), math.sin(a)]) * size * 0.35
            ctx.ink.stroke(wobble_line(c - v, c + v, rng, amp=0.4), lw, rng, name=layer)


def draw_smear(ctx, center, w, h, rng, angle=-5):
    """dry graphite / charcoal rub: long thin streaks with gaps, ragged ends"""
    th = math.radians(angle)
    rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    n = int(150 * (w / 400))
    for _ in range(n):
        y = rng.normal(0, h * 0.26)
        edge = 1 - min(abs(y) / (h * 0.75), 0.95)
        span = w * edge * rng.uniform(0.25, 0.85)
        x0 = rng.uniform(-w / 2, w / 2 - span) + rng.normal(0, w * 0.04)
        # break each streak into dashes (paper tooth catching the graphite)
        x = x0
        while x < x0 + span:
            dash = span * rng.uniform(0.08, 0.45)
            p0 = rot @ np.array([x, y]) + center
            p1 = rot @ np.array([x + dash, y + rng.normal(0, h * 0.03)]) + center
            ctx.ink.stroke(wobble_line(p0, p1, rng, amp=0.7, step=3), rng.uniform(0.6, 2.4), rng,
                           alpha=rng.uniform(0.1, 0.65) * edge, name="graphite", taper=0.25, pressure=0.7)
            x += dash + span * rng.uniform(0.01, 0.08)
    # a few stray flecks
    for _ in range(int(n * 0.15)):
        p = rot @ np.array([rng.uniform(-w * 0.55, w * 0.55), rng.normal(0, h * 0.5)]) + center
        q = p + rot @ np.array([rng.uniform(2, 14), rng.normal(0, 1)])
        ctx.ink.stroke([p, q], rng.uniform(0.6, 1.6), rng, alpha=rng.uniform(0.15, 0.5), name="graphite")


def frame_lines(ctx, rng):
    W = ctx.W
    x0, y0, x1, y1 = ctx.prect
    gl, gr = W * rng.uniform(0.015, 0.026), W * rng.uniform(0.013, 0.024)
    gt, gb = W * rng.uniform(0.014, 0.024), W * rng.uniform(0.014, 0.026)
    fl, fr, ft, fb = x0 - gl, x1 + gr, y0 - gt, y1 + gb
    lw = max(1.8, W * 0.0017)
    tilt = lambda: W * rng.normal(0, 0.003)
    ext = lambda lo, hi: W * rng.uniform(lo, hi)
    e = [ext(0.03, 0.07), ext(0.015, 0.06), ext(0.02, 0.07), ext(0.015, 0.05)]
    # horizontals
    ctx.ink.stroke(wobble_line((fl - e[0], ft + tilt()), (fr + e[1], ft + tilt()), rng, amp=0.9, bow=rng.normal(0, 1.2)),
                   lw, rng, name="pencil", taper=0.02)
    ctx.ink.stroke(wobble_line((fl - e[2], fb + tilt()), (fr + e[3], fb + tilt()), rng, amp=0.9, bow=rng.normal(0, 1.2)),
                   lw, rng, name="pencil", taper=0.02)
    # verticals (one of them may run long, like a ruler stroke that overshoots)
    long_side = rng.integers(0, 2)
    v_ext = [ext(0.02, 0.05), ext(0.04, 0.08) + (W * 0.05 if long_side == 0 else 0),
             ext(0.0, 0.03), ext(0.03, 0.07) + (W * 0.05 if long_side == 1 else 0)]
    vl = ((fl + tilt(), ft - v_ext[0]), (fl + tilt(), fb + v_ext[1]))
    vr = ((fr + tilt(), ft - v_ext[2]), (fr + tilt(), fb + v_ext[3]))
    ctx.ink.stroke(wobble_line(vl[0], vl[1], rng, amp=0.9), lw, rng, name="pencil", taper=0.02)
    ctx.ink.stroke(wobble_line(vr[0], vr[1], rng, amp=0.9), lw, rng, name="pencil", taper=0.02)
    # register the overshooting line ends so text blocks stay clear of them
    pad = W * 0.006
    ctx.lines = [(vl[0][0] - pad, fb, vl[0][0] + pad, vl[1][1] + pad), (vr[0][0] - pad, fb, vr[0][0] + pad, vr[1][1] + pad),
                 (vl[0][0] - pad, vl[0][1] - pad, vl[0][0] + pad, ft), (vr[0][0] - pad, vr[0][1] - pad, vr[0][0] + pad, ft)]
    return fl, ft, fr, fb


# ----------------------------------------------------------------------------- layouts
def get_style(spec):
    hand = spec.get("hand", "auto")
    texts = [spec.get("caption", "")] + [b if isinstance(b, str) else b.get("text", "") for b in spec.get("blocks", [])]
    if hand not in STYLES:
        hand = "script"
    return hand, dict(STYLES[hand])


def norm_blocks(spec):
    out = []
    for b in spec.get("blocks", []) or []:
        out.append({"text": b} if isinstance(b, str) else dict(b))
    return out


def place_caption(ctx, st, rng, side_pref="auto", region_w=None, y_range=(0.10, 0.90), size=None, x_frac=0.62):
    spec = ctx.spec
    text = spec.get("caption")
    if not text:
        return None
    W, H = ctx.W, ctx.H
    px0, py0, px1, py1 = ctx.prect
    pw, ph = px1 - px0, py1 - py0
    fk, base = st["caption"]
    size = size or base * W
    lh = st["cap_lh"]
    m = W * 0.06
    max_w = region_w or (W * 0.62)
    lines, size, cw, chh = fit_block(text, ctx.writer, fk, size, max_w, ph * 0.6, lh, st.get("upper"))
    # choose side: put text opposite to the main face
    if side_pref == "auto":
        side = "right"
        if ctx.faces:
            f = max(ctx.faces, key=lambda r: (r[2] - r[0]))
            if (f[0] + f[2]) / 2 > px0 + pw * 0.58:
                side = "left"
    else:
        side = side_pref
    sign = spec.get("signature")
    sign_h = st["sign"][1] * W * 1.6 if sign else 0
    best, best_score = None, -1e9
    for side_try in ([side, "left" if side == "right" else "right"]):
      for xf in (x_frac, 0.45, 0.3, 0.16):
        if side_try == "right":
            cx = min(px1 - xf * cw, W - m - cw)
            cx = max(cx, px0 + pw * 0.08)
        else:
            cx = max(px0 - (1 - xf) * cw, m)
            cx = min(cx, px1 - cw - pw * 0.08) if cw < pw else cx
        for fy in np.linspace(-0.05, 1.05, 23):
            cy = py0 + ph * fy - chh / 2
            # the caption may sit inside the photo or straddle its top / bottom edge
            over = chh * (0.35 if len(norm_blocks(spec)) <= 2 else 0.0) + ph * 0.02
            if cy < py0 - over or cy + chh > py1 + over:
                continue
            straddle = cy < py0 or cy + chh > py1
            r = (cx - size * 0.3, cy - size * 0.2, cx + cw + size * 0.3, cy + chh + sign_h)
            leg, frac = ctx.legibility(r)
            score = leg * 10 + frac * 1.5 - (1.3 if straddle else 0)
            score -= ctx.face_hit(r) / (size * size) * 4 + ctx.salient(r) * 9
            score -= abs(fy - 0.62) * 1.5
            score -= 0 if ctx.free(r) else 30
            score -= 0 if side_try == side else 2
            score += rng.normal(0, 0.15)
            if score > best_score:
                best, best_score = (cx, cy, side_try), score
    if best is None:
        best = (px1 - x_frac * cw, py0 + ph * 0.6, side)
    cx, cy, side = best
    bb = ctx.writer.block(lines, cx, cy, fk, size, st, rng, lh=lh, align="left", slant=rng.normal(0.8, 0.6))
    last = ctx.writer.last_line_boxes[-1] if ctx.writer.last_line_boxes else bb
    ctx.occupied.append(bb)
    if sign:
        sk, ss = st["sign"]
        ss *= W
        sw = ctx.writer.measure(sign, sk, ss)
        sx = last[2] - sw * rng.uniform(0.55, 0.9)   # tucked under the end of the last caption line
        sx = max(min(sx, W - m - sw), m)
        sst = dict(STYLES["script" if sk == "en_script" else "casual"])
        sb = ctx.writer.block([sign], sx, last[3] + ss * 0.1, sk, ss, sst, rng, slant=rng.normal(-1, 1))
        ctx.occupied.append(sb)
        bb = (min(bb[0], sb[0]), bb[1], max(bb[2], sb[2]), sb[3])
    return bb


def layout_frame(ctx):
    spec, rng, W, H = ctx.spec, ctx.rng, ctx.W, ctx.H
    hand, st = get_style(spec)
    a = ctx.photo.width / ctx.photo.height
    max_w = W * (0.64 if a >= 1 else 0.58)
    pw, ph = ctx.photo_box_for(max_w, H * 0.53, (0.66, 2.0))
    px = (W - pw) / 2 + W * rng.uniform(-0.015, 0.015)
    py = (H - ph) / 2 + H * rng.uniform(-0.005, 0.02)
    ctx.place_photo((px, py, pw, ph))
    fl, ft, fr, fb = frame_lines(ctx, rng)
    m = W * 0.065

    blocks = norm_blocks(spec)
    cap_side = spec.get("caption_side", "auto")
    # caption first (it decides which side is busy)
    cap_bb = place_caption(ctx, st, rng, side_pref=cap_side,
                           region_w=min(W * 0.6, (W - m) - (fl + (fr - fl) * 0.3)))
    cap_right = cap_bb is not None and (cap_bb[0] + cap_bb[2]) / 2 > W / 2

    bk, bsize = st["block"]
    bsize *= W
    lh = st["lh"]
    n = len(blocks)
    side_room_l = fl - m
    side_room_r = W - m - fr
    top_room = ft - m - H * 0.02
    bot_room = H - m - fb - H * 0.025
    slots_by_n = {
        1: ["bottom-left"],
        2: ["top-right", "bottom-left"],
        3: ["top-right", "left-side" if side_room_l > W * 0.12 else "top-left", "bottom-left"],
        4: ["top-left", "top-right", "bottom-left", "bottom-right"],
    }
    slots = slots_by_n.get(min(n, 4), [])
    if cap_bb is not None and not cap_right:
        mirror = {"left-side": "right-side", "top-left": "top-right", "top-right": "top-left",
                  "bottom-left": "bottom-right", "bottom-right": "bottom-left"}
        slots = [mirror.get(s, s) if n < 4 else s for s in slots]
    n_top = sum(1 for sl in slots[:n] if sl.startswith("top"))
    n_bot = sum(1 for sl in slots[:n] if sl.startswith("bottom"))
    for blk, slot in zip(blocks, slots):
        text = blk["text"]
        pair_w = W * (0.36 if (slot.startswith("top") and n_top == 2) or (slot.startswith("bottom") and n_bot == 2) else 0.42)
        align = blk.get("align")
        if slot.startswith("top"):
            maxh = top_room
            maxw = pair_w
            x0 = m if slot == "top-left" else W - m - maxw
            lines, s, w, h = fit_block(text, ctx.writer, bk, bsize, maxw, maxh, lh, st.get("upper"))
            if slot == "top-right":
                x0 = min(fr + W * rng.uniform(0.0, 0.06), W - m) - w
                x0 = max(x0, W * 0.5)
            else:
                x0 = max(m, fl - W * rng.uniform(0.0, 0.05))
            y0 = max(m, ft - H * rng.uniform(0.035, 0.06) - h)  # hang just above the frame, like the refs
        elif slot.startswith("bottom"):
            maxh = bot_room
            maxw = pair_w
            lines, s, w, h = fit_block(text, ctx.writer, bk, bsize, maxw, maxh, lh, st.get("upper"))
            if slot == "bottom-left":
                x0 = fl + W * rng.uniform(0.008, 0.02) if n < 4 else max(m, fl - W * 0.04)
            else:
                x0 = min(fr + W * 0.04, W - m) - w if n >= 4 else max(fr - w - W * 0.01, W * 0.5)
            y0 = fb + H * rng.uniform(0.03, 0.05)
        else:  # side
            maxw = (side_room_l if slot == "left-side" else side_room_r) + W * 0.02
            lines, s, w, h = fit_block(text, ctx.writer, bk, bsize * 0.92, maxw, ctx.prect[3] - ctx.prect[1], lh,
                                       st.get("upper"))
            x0 = m * 0.85 if slot == "left-side" else W - m * 0.85 - w
            y0 = ctx.prect[1] + (ctx.prect[3] - ctx.prect[1]) * rng.uniform(0.06, 0.14)
        if align is None:
            align = "center" if (n >= 4 and slot == "top-right" and hand == "caps") else "left"
        # keep clear of overshooting frame-line ends and of the caption: search nearby free spots,
        # prefer vertical moves, stay on the canvas, and shrink the type a little as a last resort
        obst = ctx.occupied + ([] if slot.endswith("side") else getattr(ctx, "lines", []))
        x0, y0, lines, s, w, h = settle_block(ctx, slot, x0, y0, lines, s, w, h, obst, text, bk, lh, st)
        bb = ctx.writer.block(lines, x0, y0, bk, s, st, rng, lh=lh, align=align, width=w,
                              underline=blk.get("underline", False), slant=rng.normal(0, 0.4))
        ctx.occupied.append(bb)

    common_extras(ctx, st, rng, frame=(fl, ft, fr, fb))


def settle_block(ctx, slot, x0, y0, lines, s, w, h, obst, text, fk, lh, st):
    W, H = ctx.W, ctx.H
    m = W * 0.06

    def overlap(x, y, s_, w_, h_):
        r = (x - s_ * 1.0, y - s_ * 0.9, x + w_ + s_ * 1.0, y + h_ + s_ * 0.5)
        return sum(rect_overlap(r, o) for o in obst)

    best = None
    for attempt in range(4):
        if slot.startswith("bottom"):
            dys = np.arange(0, max(H - m * 0.5 - h - y0, 0) + 1, H * 0.008)
        elif slot.startswith("top"):
            dys = -np.arange(0, max(y0 - m * 0.4, 0) + 1, H * 0.008)
        else:
            dys = np.arange(0, H * 0.25, H * 0.008)
        dxs = [0.0] + [sg * k * W * 0.02 for k in range(1, 15) for sg in (1, -1)]
        cands = []
        for dy in dys:
            for dx in dxs:
                x, y = x0 + dx, y0 + dy
                if x < m * 0.5 or x + w > W - m * 0.5 or y < m * 0.4 or y + h > H - m * 0.4:
                    continue
                cost = abs(dy) / H + 2.5 * abs(dx) / W
                cands.append((cost, x, y))
        cands.sort()
        for cost, x, y in cands:
            if overlap(x, y, s, w, h) == 0:
                return x, y, lines, s, w, h
        if cands:
            ov = min(cands, key=lambda c: overlap(c[1], c[2], s, w, h) + c[0])
            if best is None or overlap(ov[1], ov[2], s, w, h) < best[0]:
                best = (overlap(ov[1], ov[2], s, w, h), ov[1], ov[2], lines, s, w, h)
        # shrink and retry
        lines, s, w, h = fit_block(text, ctx.writer, fk, s * 0.9, W * 0.42, H, lh, st.get("upper"))
    if best is None:
        return x0, y0, lines, s, w, h
    return best[1:]


def layout_offset(ctx):
    spec, rng, W, H = ctx.spec, ctx.rng, ctx.W, ctx.H
    hand, st = get_style(spec)
    a = ctx.photo.width / ctx.photo.height
    if a >= 1.05:
        pw, ph = ctx.photo_box_for(W * 0.64, H * 0.45, (0.7, 1.6))
        py = H * 0.22
    else:
        pw, ph = ctx.photo_box_for(W * 0.56, H * 0.52, (0.66, 1.2))
        py = H * 0.245
    px = W * rng.uniform(0.05, 0.07)
    ctx.place_photo((px, py, pw, ph))
    x0, y0, x1, y1 = ctx.prect
    m = W * 0.06

    # big flowing caption crossing the right edge of the photo
    text = spec.get("caption")
    if text:
        fk, base = st["caption"]
        size = base * W * (1.15 if hand == "script" else 1.0)
        lh = st["cap_lh"]
        best, best_score = None, -1e9
        for xs in np.linspace(0.42, 0.9, 7):
            for ys in np.linspace(0.15, 0.55, 6):
                cx = x0 + pw * xs
                cy = y0 + ph * ys
                maxw = W - m - cx
                lines, s, cw, chh = fit_block(text, ctx.writer, fk, size, maxw, H - m - cy - H * 0.12, lh,
                                              st.get("upper"), min_scale=0.55)
                r = (cx, cy, cx + cw, cy + chh)
                leg, frac = ctx.legibility(r)
                score = -ctx.face_hit(r) / (s * s) * 4 - ctx.salient(r) * 6 + leg * 10 + frac * 1.5
                score += s / size * 4 - abs(ys - 0.35) * 2 + rng.normal(0, 0.15)
                if score > best_score:
                    best, best_score = (cx, cy, lines, s), score
        cx, cy, lines, s = best
        bb = [1e9, 1e9, -1e9, -1e9]
        y = cy + s * 0.8
        slant = rng.uniform(2.5, 4.5) if hand == "script" else rng.uniform(0.5, 2)
        for i, l in enumerate(lines):
            lx = cx + (W * rng.uniform(-0.03, 0.04) if i else 0)
            lx = min(lx, W - m - ctx.writer.measure(strip_markup(l), fk, s, st.get("upper")))
            b, _ = ctx.writer.line(max(lx, x0 + pw * 0.3), y, l, fk, s, st, rng, slant=slant + rng.normal(0, 0.8))
            bb = [min(bb[0], b[0]), min(bb[1], b[1]), max(bb[2], b[2]), max(bb[3], b[3])]
            y += s * lh
        ctx.occupied.append(tuple(bb))
        sign = spec.get("signature")
        if sign:
            sk, ss = st["sign"]
            ss *= W
            sw = ctx.writer.measure(sign, sk, ss)
            sb = ctx.writer.block([sign], min(bb[2] - sw, W - m - sw), bb[3] + ss * 0.3, sk, ss,
                                  STYLES["script" if sk == "en_script" else "casual"], rng)
            ctx.occupied.append(sb)

    # tiny notes: one breaking the top edge, one inside the photo
    notes = spec.get("notes", []) or []
    nk, ns = st["note"]
    ns *= W
    nst = dict(st, mode=st["mode"], rot=st["rot"] * 0.7)
    kinds = ["top", "in", "below"]
    for note, kind in zip(notes, kinds):
        lines, s, w, h = fit_block(note, ctx.writer, nk, ns, pw * 0.3, ph * 0.3, 1.15, st.get("upper"))
        if kind == "top":
            cands = [(x0 + pw * fx - w / 2, y0 - h * 0.7) for fx in (0.48, 0.38, 0.58, 0.28, 0.68)]
        elif kind == "in":
            cands = [(x0 + pw * fx - w / 2, y0 + ph * fy) for fx in np.linspace(0.15, 0.55, 5)
                     for fy in np.linspace(0.3, 0.85, 6)]
        else:
            cands = [(x0 + pw * fx, y1 + ph * 0.04) for fx in (0.05, 0.2, 0.35)]
        best, bscore = cands[0], -1e9
        for cxn, cyn in cands:
            r = (cxn, cyn, cxn + w, cyn + h)
            leg, frac = ctx.legibility(r)
            score = leg * 10 - ctx.face_hit(r) / (s * s) * 2 - ctx.salient(r) * 4 - (0 if ctx.free(r, 8) else 50)
            score -= abs(cyn - y0 - ph * 0.62) / ph * (1.5 if kind == "in" else 0)
            if score > bscore:
                best, bscore = (cxn, cyn), score
        cxn, cyn = best
        bb = ctx.writer.block(lines, cxn, cyn, nk, s, nst, rng, lh=1.15, align="center", width=w)
        ctx.occupied.append(bb)
        if kind == "in" and rng.random() < 0.7:  # tiny arrow after the note, like the reference
            draw_arrow(ctx, (bb[2] + s * 1.6, bb[3] - s * 0.4), (1, 0.05), s * 1.3, rng)

    # corner blocks if any
    blocks = norm_blocks(spec)
    bk, bsize = st["block"]
    bsize *= W
    for blk, slot in zip(blocks, ["top-right", "bottom-left"]):
        if slot == "top-right":
            lines, s, w, h = fit_block(blk["text"], ctx.writer, bk, bsize, W * 0.4, y0 - m - H * 0.03, st["lh"],
                                       st.get("upper"))
            bx, by = W - m - w, m + H * 0.02
        else:
            lines, s, w, h = fit_block(blk["text"], ctx.writer, bk, bsize, W * 0.4, H - m - y1 - H * 0.04, st["lh"],
                                       st.get("upper"))
            bx, by = x0, y1 + H * 0.04
        r = (bx, by, bx + w, by + h)
        if not ctx.free(r, 10):
            by = max(by, max(o[3] for o in ctx.occupied if rect_overlap(inflate(r, 10), o)) + H * 0.02)
        bb = ctx.writer.block(lines, bx, by, bk, s, st, rng, lh=st["lh"], width=w,
                              underline=blk.get("underline", False), align=blk.get("align", "left"))
        ctx.occupied.append(bb)

    # graphite smear in the lower whitespace
    if spec.get("smear", True) is not False:
        lowest = max([y1] + [o[3] for o in ctx.occupied])
        cyv = min(lowest + H * 0.08, H - m - H * 0.03)
        if cyv > y1 + H * 0.03:
            draw_smear(ctx, np.array([x0 + pw * rng.uniform(0.7, 0.95), cyv]), W * 0.27, H * 0.065, rng,
                       angle=rng.uniform(-8, -3))
    common_extras(ctx, st, rng, frame=None, arrows=False, squiggles=spec.get("squiggles", False))


def common_extras(ctx, st, rng, frame=None, arrows=None, squiggles=None):
    spec, W, H = ctx.spec, ctx.W, ctx.H
    arrows = spec.get("arrows", True) if arrows is None else arrows
    squiggles = spec.get("squiggles", True) if squiggles is None else squiggles
    x0, y0, x1, y1 = ctx.prect
    if arrows:
        alen = W * 0.032
        if ctx.faces:
            f = max(ctx.faces, key=lambda r: r[2] - r[0])
            fw = f[2] - f[0]
            fh = f[3] - f[1]
            cands = [((f[0] - fw * 0.08, f[1] - fh * 0.05), (1, 0.35)),     # upper-left of head pointing in
                     ((f[2] + fw * 0.06, f[1] + fh * 0.1), (-0.45, 1))]     # upper-right of head pointing down-in
            picks = cands if rng.random() < 0.6 else [cands[rng.integers(0, 2)]]
            for tip, d in picks:
                tip = (min(max(tip[0], x0 + alen * 1.3), x1 - alen * 0.5), min(max(tip[1], y0 + alen * 1.3), y1))
                r = (tip[0] - alen * 1.2, tip[1] - alen * 1.2, tip[0] + alen * 0.3, tip[1] + alen * 0.3)
                if ctx.free(r, 4) and not any(rect_overlap(r, ff) for ff in ctx.faces):
                    draw_arrow(ctx, tip, d, alen, rng)
        elif rng.random() < 0.6:
            # point at the most salient spot that is free of text
            sal = fblur(ctx.photo_sal, 6)
            ph_, pw_ = sal.shape
            yy, xx = np.unravel_index(np.argmax(sal[int(ph_ * 0.1):int(ph_ * 0.9), int(pw_ * 0.1):int(pw_ * 0.9)]), 
                                      (int(ph_ * 0.9) - int(ph_ * 0.1), int(pw_ * 0.9) - int(pw_ * 0.1)))
            cxp, cyp = x0 + xx + int(pw_ * 0.1), y0 + yy + int(ph_ * 0.1)
            d = np.array([rng.uniform(0.5, 1.0), rng.uniform(0.3, 0.8)])
            tip = (cxp - d[0] * alen * 1.2, cyp - d[1] * alen * 1.2)
            r = (tip[0] - alen * 1.2, tip[1] - alen * 1.2, tip[0] + alen * 0.3, tip[1] + alen * 0.3)
            if ctx.free(r, 4):
                draw_arrow(ctx, tip, d, alen, rng)
    if squiggles:
        cands = [(W * 0.08, H * rng.uniform(0.5, 0.6)), (W * 0.88, (frame[1] if frame else y0) - H * 0.02),
                 (W * 0.9, H * 0.62), (W * 0.1, H * 0.88)]
        cnt = 0
        for c in rng.permutation(len(cands)):
            p = cands[c]
            r = (p[0] - W * 0.03, p[1] - W * 0.03, p[0] + W * 0.03, p[1] + W * 0.03)
            if ctx.free(r, 8) and rect_overlap(r, inflate(ctx.prect, W * 0.04)) == 0:
                draw_squiggle(ctx, p, W * 0.04, rng)
                ctx.occupied.append(r)
                cnt += 1
            if cnt >= 2:
                break
    tag = spec.get("tag")
    if tag:
        fk = "en_caps"
        ctx.writer.block([tag], W * 0.012, W * 0.008, fk, W * 0.016, STYLES["caps"], rng)


# ----------------------------------------------------------------------------- main
def build(photo_path, spec, out_path):
    photo = Image.open(photo_path)
    ctx = Ctx(photo, spec)
    layout = spec.get("layout", "auto")
    if layout == "auto":
        hand, _ = get_style(spec)
        layout = "offset" if (hand == "script" and not spec.get("blocks")) else "frame"
    {"frame": layout_frame, "offset": layout_offset}[layout](ctx)
    img = ctx.render()
    img.save(out_path, quality=95)
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--spec", help="JSON file (or inline JSON string)")
    ap.add_argument("--layout", choices=["frame", "offset", "auto"])
    ap.add_argument("--hand", choices=list(STYLES) + ["auto"])
    ap.add_argument("--caption")
    ap.add_argument("--signature")
    ap.add_argument("--block", action="append", help="corner text block (repeatable, \\n = newline)")
    ap.add_argument("--note", action="append", help="tiny note (offset layout, repeatable)")
    ap.add_argument("--tag")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--width", type=int)
    ap.add_argument("--ratio", choices=list(RATIOS))
    ap.add_argument("--grade", choices=["film", "fade", "none"])
    ap.add_argument("--ink")
    ap.add_argument("--variants", type=int, default=1, help="render N seeds: out_1.png ...")
    a = ap.parse_args()

    spec = {}
    if a.spec:
        spec = json.loads(open(a.spec, encoding="utf-8").read()) if os.path.exists(a.spec) else json.loads(a.spec)
    for k in ("layout", "hand", "caption", "signature", "tag", "seed", "width", "ratio", "grade", "ink"):
        v = getattr(a, k)
        if v is not None:
            spec[k] = v.replace("\\n", "\n") if isinstance(v, str) else v
    if a.block:
        spec["blocks"] = [b.replace("\\n", "\n") for b in a.block]
    if a.note:
        spec["notes"] = [n.replace("\\n", "\n") for n in a.note]
    out = a.out or os.path.splitext(a.image)[0] + "_poster.png"
    if a.variants > 1:
        root, ext = os.path.splitext(out)
        s0 = int(spec.get("seed", 7))
        for i in range(a.variants):
            sp = dict(spec, seed=s0 + i * 101)
            print(build(a.image, sp, f"{root}_{i + 1}{ext or '.png'}"))
    else:
        print(build(a.image, spec, out))


if __name__ == "__main__":
    main()
