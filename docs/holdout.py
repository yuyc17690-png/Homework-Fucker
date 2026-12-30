"""Create disjoint glyph splits and run the repository's unchanged shape trainer."""
from pathlib import Path
import argparse
import csv
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

SPLITS = {
    "zh": ("清河日林天空花雨白雪和海江草木田竹秋冬夏夜心手文字知行小大上下左右西北東南長短讀書安好笑人生世界晨晚時遠近向平看見高地家", "新青松雲晴", "春風山水明月星光"),
    "en": ("abcdfghijlmpqruv", "wxz", "notesky"),
}


def glyph(font, char):
    img = Image.new("L", (240, 240), 255)
    ImageDraw.Draw(img).text((120, 120), char, font=font, anchor="mm", fill=0)
    return img


def load_font(path):
    # Some older TrueType hint programs fail with newer FreeType releases.
    # Drop hints in memory only. Keep the glyph outlines unchanged.
    from io import BytesIO
    from fontTools.ttLib import TTFont
    font = TTFont(path)
    for table in ("fpgm", "prep", "cvt "):
        if table in font:
            del font[table]
    if "glyf" in font:
        for glyph_name in font.getGlyphOrder():
            font["glyf"][glyph_name].removeHinting()
    buf = BytesIO()
    font.save(buf)
    buf.seek(0)
    return ImageFont.truetype(buf, 144)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=SPLITS)
    parser.add_argument("guide_font")
    parser.add_argument("target_font")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    guide, target = [load_font(p) if args.language == "zh" else ImageFont.truetype(p, 144) for p in (args.guide_font, args.target_font)]
    groups = SPLITS[args.language]
    labels = "".join(groups)
    assert len(set(labels)) == len(labels)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = args.out / "samples.csv"
    with manifest.open("w", newline="", encoding="utf8") as file:
        writer = csv.writer(file)
        writer.writerow(["writer", "label", "parent", "path", "split", "guide"])
        for split, chars in zip(("train", "val", "test"), groups):
            for char in chars:
                filenames = [f"{ord(char)}-{role}.png" for role in ("guide", "target")]
                for font, name in zip((guide, target), filenames):
                    image = glyph(font, char)
                    if image.tobytes() == glyph(font, chr(0x10FFFF)).tobytes():
                        raise ValueError(f"Missing glyph {char}")
                    image.save(args.out / name)
                writer.writerow([args.language, char, ord(char), filenames[1], split, filenames[0]])
    train = Path(__file__).resolve().parents[1] / "skills/homeworkfucker-handwriting-skill/scripts/train.py"
    subprocess.run([sys.executable, str(train), str(manifest), str(args.out / "run"),
                    "--task", "shape", "--steps", "500", "--seed", "744"], check=True)


if __name__ == "__main__":
    main()
