"""Text-conditioned ink decoder. Inference requires no crops or font files."""
import json
import random
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import torch
from torch import nn
import torch.nn.functional as F

SYMBOLS = set("=+−-×÷<>≤≥()[]{}|.,，。、:：;；")
SUPER = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789"))


class LineInk(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.code = nn.Embedding(count, 48, padding_idx=0)
        self.style = nn.Embedding(10, 12)
        self.seed = nn.Sequential(nn.Linear(60, 160), nn.SiLU(), nn.Linear(160, 640))
        layers = []
        for a, b in [(32, 32), (32, 20), (20, 12)]:
            layers.extend([nn.Conv2d(a, 4*b, 3, padding=1), nn.PixelShuffle(2), nn.SiLU()])
        self.decode = nn.Sequential(*layers, nn.Conv2d(12, 1, 3, padding=1))

    def forward(self, ids, variants):
        b, n = ids.shape
        z = self.seed(torch.cat([self.code(ids), self.style(variants)], -1))
        # Decode across slot boundaries, so actual phrase targets can teach joins.
        z = z.view(b,n,32,5,4).permute(0,2,3,1,4).reshape(b,32,5,n*4)
        return self.decode(z)


def content(lines):
    return " ".join(row if isinstance(row,str) else row["text"] for row in lines)


def canonical(s):
    return "".join(SUPER.get(c,c) for c in s)


def clean(g):
    a = Image.fromarray(g)
    box = a.point(lambda v: 255 if v>60 else 0).getbbox()
    if not box:
        raise ValueError("Empty ink")
    return a.crop(box)


def label_size(s, img):
    if len(s)>1:
        return 32*len(s)-5, 28
    if s in "，。.,、:：;；":
        return 8, 9
    if s in "−-=":
        return 20, 10 if s=="=" else 4
    if s in "|()[]{}":
        return 3 if s=="|" else 10, 29
    if s in SYMBOLS:
        return 19, 18
    if s.isdigit():
        return max(12,min(17,round(23*img.width/img.height))),22
    if s.isascii():
        h = 20 if s in "acemnorsuvwxz" else 26
        return max(6,min(28,round(h*img.width/img.height))),h
    q = img.width/img.height
    return max(16,min(29,round(27*q**.65))),max(5,min(32,round(28/q**.55)))


def segment(text, vocab):
    i=0
    while i<len(text):
        block=next((text[i:i+n] for n in range(min(6,len(text)-i),1,-1)
                    if text[i:i+n] in vocab and not any(c in SYMBOLS or c in SUPER for c in text[i:i+n])),text[i])
        yield block
        i+=len(block)


def data(folder, text, guide):
    samples = defaultdict(list)
    with np.load(folder/"bank.npz",allow_pickle=False) as bank:
        for i,key in enumerate(bank["keys"]):
            if f"skip{i}" in bank:
                continue
            s = str(key)
            if len(s)>1 and s.startswith("@"):
                s = s[1:]
            if not 1<=len(s)<=6 or any(c.isspace() for c in s):
                continue
            if len(s)>1 and any(c in SYMBOLS or c in SUPER for c in s):
                continue
            # Preserve native stroke detail for Han, keep legacy positional crops elsewhere.
            key = f"raw{i}" if all("\u3400" <= c <= "\u9fff" for c in s) else f"g{i}"
            img = clean(bank[key] if key in bank else bank[f"g{i}"])
            samples[s].append(img)
    aux = []
    missing = sorted({canonical(k) for k in segment(text,samples) if not k.isspace() and canonical(k) not in samples})
    if missing and not guide:
        raise ValueError("Need individual samples or explicit --guide for: "+"".join(missing))
    if missing:
        font=ImageFont.truetype(str(guide),104)
        def draw(c):
            im=Image.new("L",(160,160))
            if c in "−|":
                points=[(15,82),(145,78)] if c=="−" else [(80,10),(78,150)]
                ImageDraw.Draw(im).line(points,fill=255,width=10)
                return im
            ImageDraw.Draw(im).text((80,80),c,font=font,fill=255,anchor="mm")
            return im
        unknown=draw(chr(0x10ffff)).tobytes()
        for c in missing:
            im=draw(c)
            if not im.getbbox() or im.tobytes()==unknown:
                raise ValueError("No glyph in auxiliary font for "+c)
            if ord(c)>=0x3400 and c not in SYMBOLS:
                thin=im.filter(ImageFilter.MinFilter(3))
                if thin.getbbox():
                    im=thin
            samples[c].append(im.crop(im.getbbox()))
            aux.append(c)
    return samples,aux


def fit_line(folder,lines,guide,steps,seed):
    if steps<1 or (folder/"line.pt").exists():
        raise ValueError("Use positive steps and a fresh project without line.pt")
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    rng=random.Random(seed)
    device="cuda" if torch.cuda.is_available() else "cpu"
    samples,aux=data(folder,content(lines),guide)
    if any("\u3400" <= c <= "\u9fff" for c in content(lines)):
        from detail import train_detail
        return train_detail(folder,samples,aux,steps,seed,device)
    chars=" "+"".join(sorted(set("".join(samples))))
    records, singles, phrases=[],[],[]
    for s,images in samples.items():
        for v,img in enumerate(images[:5]):
            # Normalize pale pen and heavy scans before training, not by character identity.
            a=np.asarray(img,dtype=np.float32)
            a=np.minimum(255,a*min(1.55,255/max(1,np.percentile(a,95))))
            if a.mean()>87:
                soft=np.asarray(img.filter(ImageFilter.MinFilter(3)))
                a=a*.74+soft*.26
            img=Image.fromarray(np.uint8(a))
            # Reserve separate style slots for coupled phrases and isolated glyphs.
            if len(s)>1:
                v+=5
            w,h=label_size(s,img)
            canvas=Image.new("L",(192,40))
            canvas.paste(img.resize((w,h),Image.Resampling.LANCZOS),((32*len(s)-w)//2,(40-h)//2))
            (singles if len(s)==1 else phrases).append(len(records))
            records.append((s,v,np.asarray(canvas)))
    if not singles or not any(records[i][0] not in aux for i in singles):
        raise ValueError("Need genuine individual ink samples")
    X=torch.tensor([[chars.index(c) for c in s.ljust(6)] for s,v,a in records],device=device)
    V=torch.tensor([[v]*6 for s,v,a in records],device=device)
    Y=torch.tensor(np.stack([a for s,v,a in records]),device=device).float()[:,None]/255
    model=LineInk(len(chars)).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00022)
    for i in range(steps):
        ids=rng.choices(phrases or singles,k=8)+rng.choices(singles,k=4)
        shift=rng.randrange(7-max(len(records[j][0]) for j in ids))
        x=X[ids].roll(shift,1)
        y=Y[ids].roll(32*shift,3)
        v=V[ids].roll(shift,1)
        if i>=steps//3:
            # Recombine unrelated neighbors to teach separation, especially operators.
            j=torch.tensor(rng.choices(singles,k=72),device=device).view(12,6)
            x=torch.cat([x,X[j,0]])
            v=torch.cat([v,V[j,0]])
            y=torch.cat([y,Y[j,0,:,:32].permute(0,2,1,3).reshape(12,1,40,192)])
        logits=model(x,v)
        loss=5*(F.binary_cross_entropy_with_logits(logits,y,reduction="none")*(1+1.2*y)).mean()
        for k in (1,3):
            a,b=[F.avg_pool2d(t,k,1,k//2) for t in (logits.sigmoid(),y)]
            loss=loss+1-2*(a*b).sum()/(a.square().sum()+b.square().sum()+1e-6)
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
    # Rank real variants by reconstruction and edge spill, not held-out performance.
    ranking=defaultdict(list)
    with torch.no_grad():
        for start in range(0,len(records),32):
            sl=slice(start,start+32)
            y=model(X[sl],V[sl]).sigmoid()
            for j,(s,v,_) in enumerate(records[sl]):
                pred=y[j,0,:,:32*len(s)]
                target=Y[start+j,0,:,:32*len(s)]
                dice=2*(pred*target).sum()/(pred.square().sum()+target.square().sum()+1e-6)
                rank=float(dice-.3*pred[:,[0,-1]].mean())
                density=float(target.mean())*40*32/max(1,np.prod(label_size(s,samples[s][v%5])))
                rank-=.44*abs(density-.29)
                if s.isdigit():
                    ratio=samples[s][v].width/samples[s][v].height
                    rank-=.65*abs(ratio-.62)
                ranking[s].append((rank,v))
    choices={s:[v for score,v in sorted(rr,reverse=True) if score>=max(rr)[0]-.035]
             for s,rr in ranking.items()}
    report=dict(steps=steps,seed=seed,device=device,individuals=len(singles),
                phrases=len(phrases),auxiliary=aux,training_loss=float(loss.detach()))
    torch.save(dict(state=model.cpu().state_dict(),chars=chars,choices=choices,limits={k:len(v) for k,v in ranking.items()},report=report),folder/"line.pt")
    (folder/"line.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    print(report)
