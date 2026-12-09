#!/usr/bin/env python3
"""
Self-test for photo-notes-poster: checks that this machine renders the SAME visual design and fonts
as the reference machine.

    python3 scripts/selftest.py

1. Checks the dependencies and the bundled fonts / face model.
2. Renders assets/samples/dog.jpg with examples/frame_caps.json at 900 px wide.
3. Compares the result pixel by pixel with assets/selftest_reference.png.
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

ok = True


def report(flag, msg):
    global ok
    ok = ok and flag
    print(("  [ok]   " if flag else "  [FAIL] ") + msg)


print("photo-notes-poster self-test")
print("1) dependencies")
try:
    import numpy as np
    from PIL import Image, ImageFont
    import PIL
    report(True, f"pillow {PIL.__version__}, numpy {np.__version__}")
except Exception as e:  # pragma: no cover
    report(False, f"pillow / numpy missing: {e}  ->  pip install -r requirements.txt")
    sys.exit(1)
try:
    import cv2
    report(hasattr(cv2, "FaceDetectorYN"), f"opencv {cv2.__version__} (FaceDetectorYN needs >= 4.8)")
except Exception:
    report(False, "opencv missing -> face/subject avoidance off, layout will differ. pip install opencv-python-headless")
try:
    import fontTools  # noqa
    report(True, "fonttools")
except Exception:
    report(False, "fonttools missing -> pip install fonttools")

print("2) bundled assets")
import make_poster as mp  # noqa: E402

for key in ("en_script", "en_fine", "en_caps", "en_casual", "fallback"):
    try:
        p = mp.font_path(key)
        bundled = p.startswith(mp.FONT_DIR)
        report(bundled, f"{key:10s} -> {os.path.basename(p)}" + ("" if bundled else "  (NOT the bundled font!)"))
    except Exception as e:
        report(False, f"{key}: {e}")
model = os.path.join(ROOT, "models", "face_detection_yunet_2023mar.onnx")
report(os.path.exists(model), "YuNet face model")

print("3) render + compare with reference")
ref_path = os.path.join(ROOT, "assets", "selftest_reference.png")
with tempfile.TemporaryDirectory() as td:
    out = os.path.join(td, "t.png")
    import json
    spec = json.load(open(os.path.join(ROOT, "examples", "frame_caps.json"), encoding="utf-8"))
    spec["width"] = 900
    mp.build(os.path.join(ROOT, "assets", "samples", "dog.jpg"), spec, out)
    a = np.asarray(Image.open(out).convert("RGB")).astype(np.int16)
    b = np.asarray(Image.open(ref_path).convert("RGB")).astype(np.int16)
    if a.shape != b.shape:
        report(False, f"size differs {a.shape} vs {b.shape}")
    else:
        d = np.abs(a - b)
        mean = float(d.mean())
        changed = float((d.max(axis=2) > 40).mean() * 100)
        same = mean < 1.5 and changed < 1.0
        report(same, f"mean |diff| = {mean:.3f} / 255, strongly changed pixels = {changed:.3f}%"
               + ("  -> identical design" if mean < 0.05 else ("  -> same design (tiny library-level noise)" if same else
                  "  -> output differs from the reference: check the versions above")))

print("\nRESULT:", "PASS - this install reproduces the reference look" if ok else "FAIL - see messages above")
sys.exit(0 if ok else 1)
