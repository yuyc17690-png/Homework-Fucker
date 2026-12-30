"""Portable end-to-end regression using locally drawn, synthetic ink."""
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image, ImageDraw, ImageFont

script = Path(__file__).resolve().parent / "skills/homeworkfucker-handwriting-skill/scripts/writer.py"
font = Path(sys.argv[1]).resolve()
ImageFont.truetype(str(font), 100)
with TemporaryDirectory() as tmp:
    root = Path(tmp)
    project = root / "profile"
    lines = []
    for i, (split, text) in enumerate(zip(["train","val","test"], ["abcd","efgh","ijkl"])):
        page = Image.new("L", (300, 240), 255)
        d = ImageDraw.Draw(page)
        for j in range(4):
            x = 30 + j*52
            d.line([(x+6,37),(x+10+6*i+3*j,72),(x+40,40+i+3*j)],fill=0,width=3)
        page.save(root / f"{i}.png")
        lines.append(dict(file=f"{i}.png",box=[30,25,238,85],text=text,
                          cuts=[0,52,104,156,208],baseline=48,split=split))
    sys.path.insert(0,str(script.parent))
    from ink_profile import propose
    import numpy as np
    probe=Image.new("L",(300,240),255)
    probe.paste(page,(0,0))
    probe.paste(page.crop((0,20,300,90)),(0,120))
    boxes=list(propose(np.asarray(probe),["ijkl","ijkl"]))
    assert len(boxes)==2 and boxes[0]["pitch"]==100
    lines[0]={"file":"0.png","lines":["abcd"],"split":"train"}
    spec = root / "lines.json"
    spec.write_text(json.dumps(lines),encoding="utf8")
    def invoke(action,*args):
        subprocess.run([sys.executable,"-B",str(script),action,str(project),*map(str,args)],check=True)
    invoke("scan","--input",spec)
    invoke("train","--guide",font,"--steps",4)
    text = root / "request.txt"
    text.write_text("abcd m\n"*32,encoding="utf8")
    out = root / "result"
    invoke("write","--input",text,"--out",out,"--guide",font)
    a = json.loads((out/"audit.json").read_text(encoding="utf8"))
    assert a["pages"]>=2 and a["review"]==["m"]
    assert "".join(t["token"] for t in a["tokens"])=="abcdm"*32
    assert (out/"pages.pdf").read_bytes().startswith(b"%PDF")
    for path in out.glob("page-*.png"):
        with Image.open(path) as page:
            assert page.size==(3072,4344)
            page.verify()
    print("Workflow passed")

    isolated = root / "weights"
    isolated.mkdir()
    target = root / "line.txt"
    target.write_text("abcd ab", encoding="utf8")
    invoke("learn-lines","--input",target,"--steps",350)
    (project/"line.pt").rename(isolated/"line.pt")
    assert len(list(isolated.iterdir()))==1
    generated=root/"generated"
    subprocess.run([sys.executable,"-B",str(script),"generate",str(isolated),
                    "--input",str(target),"--out",str(generated)],check=True)
    report=json.loads((generated/"audit.json").read_text(encoding="utf8"))
    assert "".join(t["token"] for t in report["tokens"])=="abcdab"
    assert all("line-decoder" in t["events"] for t in report["tokens"])
    target.write_text("?",encoding="utf8")
    failed=subprocess.run([sys.executable,"-B",str(script),"generate",str(isolated),
                          "--input",str(target),"--out",str(root/"unknown")],capture_output=True)
    assert failed.returncode and b"No trained token" in failed.stderr
    print("Isolated decoder and missing-token check passed")
