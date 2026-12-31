"""Reproduce the README example with Caveat. Run from the repository root."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] /
                       "skills/homeworkfucker-handwriting-skill/scripts"))
from line_ink import LineInk, fit_line


def main(font_path, out):
    out.mkdir(parents=True, exist_ok=False)
    font = ImageFont.truetype(font_path, 108)
    words = ["sky", "blue"]
    keys = sorted(set("".join(words))) + words
    bank = {}
    for i, key in enumerate(keys):
        im = Image.new("L", (480, 200))
        ImageDraw.Draw(im).text((40, 16), key, fill=255, font=font)
        bank[f"g{i}"] = np.asarray(im)
        if key in words:
            im.crop(im.getbbox()).save(out / (key + ".png"))
    np.savez_compressed(out / "bank.npz", keys=keys, **bank)
    text = "blue sky"
    fit_line(out, [text], None, 1000, 218)
    ck = torch.load(out / "line.pt", map_location="cpu", weights_only=True)
    model = LineInk(len(ck["chars"]))
    model.load_state_dict(ck["state"])
    ids = torch.tensor([[ck["chars"].index(c) for c in text]])
    variants = torch.tensor([[5 if c != " " else 0 for c in text]])
    with torch.no_grad():
        ink = model.eval()(ids, variants).sigmoid()[0, 0]
    Image.fromarray((ink.numpy()*255).round().astype("uint8")).save(out / "prediction.png")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
