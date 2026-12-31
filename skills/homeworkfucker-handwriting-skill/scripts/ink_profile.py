"""Writer-specific observations and a context model of character advances."""
from pathlib import Path
from collections import defaultdict
import json
import csv
from PIL import ImageDraw, ImageFont
import cv2 as cv
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn


def crop(g):
    y, x = np.where(g > 75)
    if not len(x):
        raise ValueError("Empty ink crop")
    return g[y.min():y.max()+1, x.min():x.max()+1], int(y.min())


def describe(g):
    a, top = crop(g)
    h, w = a.shape
    bw = (a > 110).astype("uint8")
    y, x = np.where(bw)
    if not len(x):
        raise ValueError("Faint ink crop")
    # Direction of near-vertical ink edges, not a pen trajectory.
    dx = cv.Sobel(a, cv.CV_32F, 1, 0)
    dy = cv.Sobel(a, cv.CV_32F, 0, 1)
    ok = (abs(dx) > 180) & (abs(dy) < .8*abs(dx))
    angle = np.degrees(np.arctan(np.median(dy[ok]/dx[ok]))) if ok.any() else 0
    b = np.pad(bw, 1)
    perimeter = sum(cv.arcLength(c, True) for c in cv.findContours(
        b, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0])
    return dict(height=h, width=w, ratio=w/h, cx=float(x.mean()/w), cy=float(y.mean()/h),
                slant=float(angle), stroke=float(2*b.sum()/max(1, perimeter)),
                components=cv.connectedComponents(b)[0]-1, bottom=top+h)


def propose(page, texts):
    """Project upright, single-column pages onto the vertical axis."""
    if not texts or not all(isinstance(t,str) and t.strip() for t in texts):
        raise ValueError("Provide one transcription per nonempty line")
    h,w=page.shape
    ink=cv.adaptiveThreshold(page,255,cv.ADAPTIVE_THRESH_GAUSSIAN_C,cv.THRESH_BINARY_INV,max(9,(w//55)|1),15)
    lines=cv.morphologyEx(ink,cv.MORPH_OPEN,np.ones((1,max(15,w//5)),np.uint8))
    ink=cv.subtract(ink,lines)
    active=(np.count_nonzero(ink,axis=1)>max(1,w*.005)).astype("uint8")
    active=cv.morphologyEx(active[:,None],cv.MORPH_CLOSE,np.ones((max(3,h//350),1),np.uint8))
    edge=np.diff(np.r_[0,active[:,0].astype(int),0])
    bands=[(int(l),int(u)) for l,u in zip(np.where(edge>0)[0],np.where(edge<0)[0]) if u-l>=max(4,h//200)]
    if len(bands)!=len(texts):
        raise ValueError(f"Detected {len(bands)} lines for {len(texts)} labels. Supply explicit boxes")
    pitch=int(np.median(np.diff([b for a,b in bands]))) if len(bands)>1 else int(1.4*(bands[0][1]-bands[0][0]))
    for i,((l,u),text) in enumerate(zip(bands,texts)):
        xs=np.where(ink[l:u].any(axis=0))[0]
        top=max((bands[i-1][1]+l)//2 if i else 0,l-3)
        bottom=min((bands[i+1][0]+u)//2 if i+1<len(bands) else h,u+3)
        yield dict(box=[max(0,int(xs[0])-2),top,min(w,int(xs[-1])+3),bottom],
                   text=text,pitch=pitch,baseline=u-top,auto_box=True)


def scan(spec, out):
    """Read annotated line boxes. Explicit cuts override low-ink proposals."""
    records = json.loads(spec.read_text(encoding="utf-8-sig"))
    keys, arrays, seq, audit = [], {}, [], []
    baselines = defaultdict(list)
    lefts = []
    def add(k, g, raw=None):
        if raw is not None:
            arrays[f"raw{len(keys)}"] = raw
        arrays[f"g{len(keys)}"] = g
        keys.append(k)
    expanded=[]
    for item in records:
        if "lines" in item:
            with Image.open(spec.parent/item["file"]) as im:
                page=np.array(ImageOps.exif_transpose(im).convert("L"))
            expanded.extend({**item,**entry} for entry in propose(page,item["lines"]))
        else:
            expanded.append(item)
    for r in expanded:
        path = spec.parent / r["file"]
        with Image.open(path) as im:
            page = np.array(ImageOps.exif_transpose(im).convert("L"))
        text = r["text"]
        x,y,u,v = r["box"]
        if not (0 <= x < u <= page.shape[1] and 0 <= y < v <= page.shape[0] and text.strip()):
            raise ValueError(r["box"])
        gray = page[y:v,x:u]
        bg = cv.dilate(gray, np.ones((15,15),np.uint8))
        a = np.clip((bg.astype(float)-gray-24)*1.7,0,255).astype("uint8")
        # Remove only page-spanning rules. Preserve intersections.
        rule = cv.morphologyEx(a, cv.MORPH_OPEN, np.ones((1,max(12,int(.8*(u-x)))),np.uint8))
        neigh = cv.dilate(cv.subtract(a,rule),np.ones((5,1),np.uint8))
        # A short horizontal stroke can span the entire crop of a single glyph.
        if len(text.strip()) > 1:
            a[(rule>0)&(neigh<50)] = 0
        base = r.get("baseline", round(.8*(v-y)))
        pitch = r.get("pitch", v-y)
        if pitch <= 0 or not 0 <= base <= v-y:
            raise ValueError("Bad baseline or pitch")
        scale = 43/pitch
        baselines[r["file"]].append(y+base)
        lefts.append(x/page.shape[1])
        def norm(l,h):
            g = cv.warpAffine(a[:,l:h], np.float32([[scale,0,0],[0,scale,34-base*scale]]),
                              (max(1,round((h-l)*scale)),50))
            crop(g)
            return g
        cuts = r.get("cuts")
        if cuts is None:
            cuts = [0]
            step = (u-x)/len(text)
            for j in range(1,len(text)):
                k = np.arange(max(cuts[-1]+1,round((j-.30)*step)),min(u-x,round((j+.30)*step)+1))
                if not len(k):
                    raise ValueError("Too few pixels per character")
                cuts.append(int(k[np.argmin(a[:,k].mean(0)+30*((k-j*step)/step)**2)]))
            cuts.append(u-x)
        if len(cuts)!=len(text)+1 or cuts[0]!=0 or cuts[-1]!=u-x or min(np.diff(cuts))<1:
            raise ValueError("Check cuts against text")
        spans = r.get("phrases", [])
        if any(not 0 <= l < h <= len(text) or not 2 <= h-l <= 6 or
               not all("\u3400" <= c <= "\u9fff" for c in text[l:h]) for l,h in spans):
            raise ValueError("Check phrase spans against text")
        # Exclude ambiguous cuts only from neural singles, preserving phrase supervision.
        excluded = r.get("exclude_singles", [])
        if any(type(i) is not int or not 0 <= i < len(text) for i in excluded):
            raise ValueError("Invalid excluded position")
        for pos,(c,l,h) in enumerate(zip(text,cuts,cuts[1:])):
            if not c.isspace():
                if pos in excluded:
                    arrays[f"skip{len(keys)}"] = np.uint8(1)
                add(c,norm(l,h),a[:,l:h])
        import re
        automatic = set()
        for m in re.finditer(r"\S+",text):
            l,h = m.span()
            if 1<h-l<=16:
                automatic.add((l,h))
                add("@"+m[0],norm(cuts[l],cuts[h]),a[:,cuts[l]:cuts[h]])
                seq.append([r["file"],m[0],np.diff(cuts[l:h+1]).tolist()])
        for l,h in sorted(set(map(tuple,spans))):
            if (l,h) not in automatic:
                add("@"+text[l:h],norm(cuts[l],cuts[h]),a[:,cuts[l]:cuts[h]])
        audit.append(dict(exclude_singles=excluded,phrases=spans,file=r["file"],text=text,cuts=cuts,proposed="cuts" not in r,auto_box=r.get("auto_box",False),
                          baseline=base,split=r.get("split"),pitch=pitch,page_height=page.shape[0],box=r["box"]))
    steps = [float(d) for b in baselines.values() for d in np.diff(sorted(set(b))) if d>0]
    if not keys:
        raise ValueError("No glyphs")
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/"bank.npz",keys=keys,**arrays)
    for k,data in [("lines",seq),("cuts",audit),("page",dict(left=float(np.median(lefts)),
                   pitch_px=float(np.median(steps)) if steps else None,
                   pitch_ratio=float(np.median([r["pitch"]/r["page_height"] for r in audit]))))]:
        (out/f"{k}.json").write_text(json.dumps(data,ensure_ascii=False),encoding="utf8")


def load(path):
    bank = defaultdict(list)
    with np.load(path,allow_pickle=False) as data:
        for i,k in enumerate(data["keys"]):
            bank[str(k)].append(data[f"g{i}"])
    return bank


def features(s):
    return torch.tensor([[c.isascii(), c.isupper(), c in "iltjf", c in "mwMW",
                          c in "gjpqy", c in "ftr", c.isdigit(), c in "一二三十人小"]
                         for c in s],dtype=torch.float32).T


class Rhythm(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(8,12,3,padding=1),nn.Tanh(),nn.Conv1d(12,1,1))
    def forward(self,x):
        y = self.net(x).flatten()
        return (y-y.mean()).clamp(-.42,.5)


def fit(folder):
    torch.manual_seed(744)
    torch.set_num_threads(2)
    bank = load(folder/"bank.npz")
    info = defaultdict(list)
    for k,gs in bank.items():
        group = ("word" if k.startswith("@") else "single")+("_latin" if k.lstrip("@").isascii() else "_han")
        for g in gs:
            info[group].append(describe(g))
    stats = {k:{f:float(np.median([a[f] for a in items])) for f in items[0]} for k,items in info.items()}
    records = json.loads((folder/"lines.json").read_text(encoding="utf8"))
    result = {"stats":stats,"unique":len(bank),"observations":sum(map(len,bank.values())),"models":{}}
    for name in ("latin","han"):
        selected=[(str(p),s,w) for p,s,w in records if len(s)>1 and s.isascii()==(name=="latin")]
        groups=sorted({p for p,s,w in selected})
        if len(groups)<3:
            continue
        parts=[[],[],[]]
        for p,s,w in selected:
            if len(s)!=len(w) or min(w)<=0:
                raise ValueError("Invalid measured advances")
            part = 2 if p==groups[-1] else 1 if p==groups[-2] else 0
            t=torch.tensor(w,dtype=torch.float32)
            parts[part].append((features(s),t/t.mean()-1))
        report=result["models"][name]={}
        model=Rhythm()
        opt=torch.optim.AdamW(model.parameters(),lr=.012,weight_decay=.08)
        def err(data,gain):
            return float(torch.cat([(gain*model(x)-y).abs() for x,y in data]).mean().detach())
        best=float("inf")
        for epoch in range(101):
            loss=torch.cat([(model(x)-y).square() for x,y in parts[0]]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if epoch%5==0:
                for gain in (0.,.4,.7,1.):
                    score=err(parts[1],gain)
                    if score<best:
                        best=score
                        report.update(gain=gain,epoch=epoch)
                        torch.save(model.state_dict(),folder/f"{name}.pt")
        model.load_state_dict(torch.load(folder/f"{name}.pt",map_location="cpu",weights_only=True))
        report.update(counts=[len(x) for x in parts],val_group=groups[-2],test_group=groups[-1],
                      test_mae=[err(parts[2],g) for g in (0.,report["gain"])])
    (folder/"profile.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    return result



def prepare(folder, font_path):
    """Make isolated training files from manually confirmed source groups."""
    data = json.loads((folder/"cuts.json").read_text(encoding="utf8"))
    groups = {}
    for r in data:
        if r["split"] not in ("train","val","test") or groups.setdefault(r["file"],r["split"])!=r["split"]:
            raise ValueError("Assign one split per source page before training")
    if len(set(groups.values()))<3:
        raise ValueError("Need independent train, val and test pages")
    font=ImageFont.truetype(str(font_path),120)
    def glyph(c):
        im=Image.new("L",(192,192),255)
        ImageDraw.Draw(im).text((96,96),c,font=font,anchor="mm",fill=0)
        return im
    missing=glyph(chr(0x10ffff)).tobytes()
    labels={}
    rows=[]
    i=0
    dest=folder/"crops"
    dest.mkdir(exist_ok=False)
    with np.load(folder/"bank.npz",allow_pickle=False) as a:
        for r in data:
            for c in r["text"]:
                if c.isspace():
                    continue
                while a["keys"][i].startswith("@") and len(a["keys"][i])>1:
                    i+=1
                if a["keys"][i]!=c:
                    raise ValueError("Changed scan order")
                g=a[f"g{i}"]
                i+=1
                if not c.isalpha() or labels.setdefault(c,r["split"])!=r["split"]:
                    continue
                guide=glyph(c)
                if guide.tobytes()==missing:
                    raise ValueError("Guide lacks "+c)
                guide.save(dest/f"guide{i}.png")
                Image.fromarray(255-g).save(dest/f"ink{i}.png")
                rows.append(["writer",c,r["file"],f"crops/ink{i}.png",r["split"],f"crops/guide{i}.png"])
    if len({row[4] for row in rows})<3:
        raise ValueError("No disjoint alphabetic labels in one or more splits")
    with (folder/"samples.csv").open("x",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow("writer label parent path split guide".split())
        w.writerows(rows)
