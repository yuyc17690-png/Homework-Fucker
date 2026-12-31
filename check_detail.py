"""Local regression for phrase identity, thin strokes and isolated inference."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent /
                       "skills/homeworkfucker-handwriting-skill/scripts"))
from writer import NeuralWriter, scan
from line_ink import fit_line
from detail import balance


def main():
    stroke = np.zeros((60,70), np.float32)
    stroke[5:55,12:14] = 1
    stroke[19:22,35:38] = 1
    stroke[30:40,25:58] = 1

    adjusted = balance(stroke, 4., [])
    assert np.all(adjusted[5:55,12]>.5) and adjusted[20,36]>.5 and np.all(adjusted[35,26:57]>.5)
    assert adjusted[:,19].max()==0
    with TemporaryDirectory() as temp:
        root=Path(temp)
        project=root/"model"
        boxes=[]
        for i in range(2):
            im=Image.new("L",(180,80),255)
            pen=ImageDraw.Draw(im)
            for x in [0,60,120]:
                pen.line((x+9,39,x+52,39-i*6),fill=0,width=3)
            im.save(root/f"{i}.png")
            boxes.append(dict(file=f"{i}.png", text="一一一", box=[0,0,180,80],
                              cuts=[0,60,120,180], phrases=[[0,2]], exclude_singles=[1]))
        spec=root/"spec.json"
        spec.write_text(json.dumps(boxes), encoding="utf8")
        scan(spec,project)
        with np.load(project/"bank.npz") as bank:
            assert list(bank["keys"]).count("@一一")==2
            assert bank["raw0"].shape==(80,60)
        from line_ink import data
        samples, _ = data(project, "一一", None)
        assert len(samples["一"])==4 and len(samples["一一"])==2
        fit_line(project, ["一一"], None, 300, 744)
        isolated=root/"isolated"
        isolated.mkdir()
        (project/"line.pt").rename(isolated/"line.pt")
        w=NeuralWriter(isolated,744)
        w.write(["一一 一一 一一"],root/"out")
        assert len(w.trace)==3 and len({r["variant"] for r in w.trace})==2
        assert "reused-variant" in w.trace[-1]["events"]
        assert "reused-variant" not in w.trace[0]["events"]
        try:
            w.tokens("甲")
        except ValueError as e:
            assert "No trained token" in str(e)
        else:
            raise AssertionError("unknown character accepted")
    print("Detail regression passed")


if __name__ == "__main__":
    main()
