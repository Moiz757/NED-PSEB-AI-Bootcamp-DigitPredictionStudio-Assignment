"""
How does the model cope with images unlike its training data?  python probe_uploads.py

Draws the digits 0-9 in three computer fonts and disturbs them in the ways a real
upload might be disturbed. This is a robustness check on synthetic images. It is not
a test-set result and was not used to choose the model.
"""
import json
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont, ImageOps

from data_utils import ARTIFACTS, PROJECT
from inference import load_model, predict_image

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
FONTS = ["DejaVuSans.ttf", "DejaVuSansMono.ttf", "DejaVuSans-Bold.ttf"]


def draw_digit(digit, font_name, size=180, position=(140, 140)):
    image = Image.new("L", (280, 280), 255)
    font = ImageFont.truetype(str(FONT_DIR / font_name), size)
    ImageDraw.Draw(image).text(position, str(digit), fill=0, font=font, anchor="mm")
    return image


def with_speck(image):
    image = image.copy()
    ImageDraw.Draw(image).ellipse((8, 8, 16, 16), fill=0)
    return image


CONDITIONS = {
    "clean": lambda d, f: draw_digit(d, f),
    "small and off-centre": lambda d, f: draw_digit(d, f, size=60, position=(70, 200)),
    "white on black": lambda d, f: ImageOps.invert(draw_digit(d, f)),
    "rotated 15 degrees": lambda d, f: draw_digit(d, f).rotate(15, fillcolor=255),
    "rotated 45 degrees": lambda d, f: draw_digit(d, f).rotate(45, fillcolor=255),
    "stray speck in corner": lambda d, f: with_speck(draw_digit(d, f)),
}


def main():
    bundle = load_model()
    results = {}
    for name, make in CONDITIONS.items():
        mistakes, confident = [], 0
        for font in FONTS:
            for digit in range(10):
                outcome = predict_image(make(digit, font), bundle)
                if outcome["label"] != str(digit):
                    mistakes.append(f"{digit}->{outcome['label']}")
                    confident += outcome["confidence"] >= 0.7
        total = len(FONTS) * 10
        results[name] = {"correct": total - len(mistakes), "total": total,
                         "mistakes": mistakes, "mistakes_scored_70_percent_or_more": confident}
        print(f"{name:<24} {total - len(mistakes)}/{total}  confident mistakes: {confident}  "
              f"{' '.join(mistakes)}")
    text = json.dumps(results, indent=2)
    (ARTIFACTS / "upload_probe.json").write_text(text)
    (PROJECT / "docs").mkdir(exist_ok=True)
    (PROJECT / "docs" / "upload_probe.json").write_text(text)


if __name__ == "__main__":
    main()
