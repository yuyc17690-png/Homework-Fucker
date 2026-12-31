"""Local writer: scan, fit, generate and audit. All derived files stay in the user's project."""
import argparse
import json
import re
from pathlib import Path
from collections import Counter
import numpy as np
import cv2 as cv
import torch
from PIL import Image, ImageFont, ImageDraw
from ink_profile import prepare, scan, fit, features, Rhythm, describe, crop, load
from train import Shape, Repair, render


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def resize(g,w,h):
    return cv.resize(g,(max(1,round(w)),max(1,round(h))),interpolation=cv.INTER_CUBIC)


def network(folder,name):
    ck=torch.load(folder/name/"model.pt",map_location="cpu",weights_only=True)
    if ck["task"]!=name:
        raise ValueError("Wrong checkpoint")
    model=Shape() if name=="shape" else Repair()
    model.load_state_dict(ck["state"])
    return model.eval(),ck["ref"],ck["threshold"]


def tensor(g):
    a,_=crop(g)
    scale=38/max(a.shape)
    b=resize(a,a.shape[1]*scale,a.shape[0]*scale)
    h,w=b.shape
    x,y=(48-w)//2,(48-h)//2
    z=torch.zeros(1,1,48,48)
    z[0,0,y:y+h,x:x+w]=torch.from_numpy(b).float()/255
    return z,(x,y,w,h)


class Writer:
    def __init__(self,folder,guide,seed):
        torch.set_num_threads(2)
        self.folder=folder
        self.bank=load(folder/"bank.npz")
        self.profile=read(folder/"profile.json")
        self.page=read(folder/"page.json") if (folder/"page.json").exists() else {}
        self.font=ImageFont.truetype(str(guide),120) if guide else None
        self.rng=np.random.default_rng(seed)
        self.counts=Counter()
        self.trace=[]
        self.generated=set()
        self.rhythm={}
        for lang,report in self.profile["models"].items():
            if report["gain"]:
                model=Rhythm()
                model.load_state_dict(torch.load(folder/f"{lang}.pt",map_location="cpu",weights_only=True))
                self.rhythm[lang]=(model.eval(),report["gain"])
        self.repair=network(folder,"repair") if (folder/"repair/model.pt").exists() else None

    @torch.no_grad()
    def generate(self,c):
        if not self.font or not (self.folder/"shape/model.pt").exists():
            raise ValueError(f"Missing {c!r}. Supply a crop or a guide font and shape/model.pt")
        def draw(ch):
            im=Image.new("L",(192,192))
            ImageDraw.Draw(im).text((96,96),ch,font=self.font,anchor="mm",fill=255)
            return np.asarray(im)
        g=draw(c)
        if not g.any() or np.array_equal(g,draw(chr(0x10ffff))):
            raise ValueError(f"Unsupported guide: {c!r}")
        if not hasattr(self,"shape"):
            self.shape=network(self.folder,"shape")
        net,ref,_=self.shape
        z,_=tensor(g)
        _,flow=net(z,torch.zeros(1,dtype=torch.long),ref)
        # Bound the local slope of the displacement field to avoid folded strokes.
        d=flow[0].numpy()*24
        slope=max(float(np.abs(np.diff(d,axis=i)).max()) for i in (1,2))
        d*=min(1.,.43/max(.001,slope))
        yy,xx=np.indices((48,48),dtype=np.float32)
        pred=cv.remap(z[0,0].numpy(),xx+d[0],yy+d[1],cv.INTER_CUBIC)
        a,_=crop(np.clip(pred*255,0,255).astype("uint8"))
        height=30 if not c.isascii() else (18 if c in "aceimnorsuvwxz" else 26)
        ratio=self.profile["stats"].get("single_han",{}).get("ratio",.84)
        w=height*(a.shape[1]/len(a) if c.isascii() else .55*ratio+.45*a.shape[1]/len(a))
        a=resize(a,min(42,w),height)
        tail=6 if c in "gjpqy" else 0
        self.bank[c]=[np.pad(a,((34-height+tail,16-tail),(0,0)))]
        self.generated.add(c)

    def tokens(self,text):
        result=[]
        while text:
            word=re.match(r"[A-Za-z’]+",text)
            if word:
                s=word[0]
                result.extend(["@"+s] if "@"+s in self.bank else list(s))
            else:
                s=next((text[:i] for i in range(min(len(text),16),1,-1)
                        if "@"+text[:i] in self.bank),text[0])
                result.append("@"+s if len(s)>1 else s)
            text=text[len(s):]
        return result

    @torch.no_grad()
    def spacing(self,keys):
        offsets=np.zeros(len(keys))
        for m in re.finditer("[a-zA-Z]+|[\u3400-\u9fff]+","".join(k if len(k)==1 else " " for k in keys)):
            s=m[0]
            lang="latin" if s.isascii() else "han"
            if len(s)>1 and lang in self.rhythm:
                model,gain=self.rhythm[lang]
                offsets[m.start():m.end()]=model(features(s)).numpy()*gain
        return offsets

    def sample(self,k,scale,trend):
        if not self.bank.get(k):
            self.generate(k)
        variants=self.bank[k]
        idx=self.counts[k]%len(variants)
        self.counts[k]+=1
        g=variants[idx]
        a,top=crop(g)
        info=describe(g)
        latin=k.lstrip("@").isascii()
        punct=k in ".,、。!?，：:、；;？"
        events=[]
        if k in self.generated:
            events.append("generated-review")
        if not latin and not punct:
            # Normalize around a common body centre, without stretching short bars.
            h=min(34,max(27,self.profile["stats"].get("single_han",{}).get("height",30)))
            h=h if k not in ("一","二","三") else min(h,len(a))
            t=16+h/2
        else:
            h=len(a)
            t=34-top
            if k in (".",",","。","，"):
                t=h-1 if k in ",，" else h+1
            if latin and not punct and len(k)==1 and k not in "gjpqyf":
                t=h
        w=a.shape[1]
        angle=self.page.get("latin_shear",0) if latin and not punct else 0
        if k.startswith("@") and latin:
            angle=self.page.get("word_shear",angle)
        # A word or phrase remains intact. Perturbations share a line trend.
        f=scale*3
        sy=float(self.rng.uniform(.98,1.02))
        sx=float(self.rng.uniform(.966,1.032))
        a=resize(a,w*f*sx,h*f*sy)
        pad=round(f*12)
        a=np.pad(a,((6,6),(pad,pad)))
        y,x=np.indices(a.shape,dtype=np.float32)
        dx=cv.resize(self.rng.normal(0,.74,(4,max(3,len(k)+1))).astype("float32"),a.shape[::-1],interpolation=cv.INTER_CUBIC)
        a=cv.remap(a,x+dx+(angle+trend)*(y-6-t*f*sy),y,cv.INTER_CUBIC)
        a[a<55]=0
        # Only change tiny gaps. Do not close every open counter in a character.
        tiny=cv.morphologyEx(a,cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
        if 0<np.count_nonzero((tiny>125)&(a<=125))<.035*np.count_nonzero(a):
            a=np.maximum(a,(tiny*.82).astype("uint8"))
        if not punct:
            target=self.profile["stats"].get("single_latin" if latin else "single_han",{}).get("stroke",2.)
            if info["stroke"]<.75*target:
                a=cv.dilate(a,cv.getStructuringElement(cv.MORPH_ELLIPSE,(3,3)))
                events.append("reinforce")
            elif info["stroke"]>1.48*target:
                a=cv.addWeighted(a,.55,cv.erode(a,np.ones((3,3),np.uint8)),.45,0)
                events.append("thin")
        a,cut=crop(a)
        if not np.any(a>100):
            raise ValueError("No ink: "+k)
        up=round(t*f*sy+6-cut)
        if latin and not punct and len(a)-up>8*f:
            # Compress only the descender, keeping the x-height intact.
            a=np.vstack([a[:up],resize(a[up:],a.shape[1],8*f)])
            events.append("descender")
        return a,up,idx,events

    @torch.no_grad()
    def patch(self,g):
        """Propose local repairs only where opposite endpoints support a small gap."""
        if not self.repair:
            return g,0
        net,ref,threshold=self.repair
        z,(x,y,w,h)=tensor(g)
        r,m=net(z,torch.zeros(1,dtype=torch.long),ref)
        pred=render(z,r,m,threshold)[0,0].numpy()[y:y+h,x:x+w]
        pred=resize(pred,g.shape[1],g.shape[0])
        closed=cv.morphologyEx(g,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(7,7)))
        edits=(pred>.64)&(closed>140)&(g<100)
        n=int(edits.sum())
        if 0<n<.045*np.count_nonzero(g>100):
            g=g.copy()
            g[edits]=np.minimum(255,pred[edits]*255).astype("uint8")
            return g,n
        return g,0

    def write(self,lines,out):
        out.mkdir(parents=True,exist_ok=False)
        pages=[]
        pitch=round(np.clip(self.page.get("pitch_ratio",43/1448)*4344,102,170))
        margin=round(np.clip(self.page.get("left",.075),.04,.18)*3072)
        limit=3072-180
        base=0
        for row in lines:
            if isinstance(row,str):
                row={"text":row}
            text=row["text"]
            color=row.get("color","#171921")
            size=float(row.get("size",1))*pitch/136
            if not .35<=size<=2.2:
                raise ValueError("Unsafe size")
            keys=self.tokens(text)
            offsets=self.spacing(keys)
            start=len(self.trace)
            cursor=margin+round(row.get("indent",0)*3)
            trend=float(self.rng.uniform(-.028,.028))
            new=True
            for j,k in enumerate(keys or [None]):
                if k is not None and k.isspace():
                    cursor+=round(48*size)
                    continue
                if k:
                    if not k.startswith("@") and k.isascii() and k.isalpha() and (j==0 or keys[j-1].isspace()):
                        m=re.match("[A-Za-z]+","".join(keys[j:]))
                        if m:
                            estimate=sum((self.bank[ch][0].shape[1] if self.bank.get(ch) else 17)*size*3+4 for ch in m[0])
                            if not new and cursor+estimate>limit and estimate<limit-margin:
                                cursor=margin
                                new=True
                    a,up,idx,events=self.sample(k,size,trend)
                    if len(k)==1 and k.isalnum() and not k.isascii():
                        a,n=self.patch(a)
                        if n:
                            events.append(f"patch:{n}")
                    if cursor+a.shape[1]>limit:
                        if new:
                            raise ValueError("Token too wide: "+k)
                        cursor=margin
                        new=True
                if new:
                    if not pages or base+pitch>4110:
                        im=Image.new("RGB",(3072,4344),"white")
                        pages.append(im)
                        draw=ImageDraw.Draw(im)
                        base=375-pitch
                        for yy in range(375,4111,pitch):
                            draw.line((margin-8,yy,limit,yy),fill="#c1c7d6" if yy>375 else "#889ec9",width=2)
                    base+=pitch
                    new=False
                if not k:
                    break
                if cursor<0:
                    raise ValueError("Negative left edge")
                y=base-up+round(size*(1.7*np.sin(j*.68)+self.rng.uniform(-1.4,1.4)))
                if y<0 or y+len(a)>4344:
                    raise ValueError("Page overflow")
                if self.trace and self.trace[-1]["page"]==len(pages):
                    for old in reversed(self.trace):
                        if old["page"]!=len(pages) or old["base"]<base-2*pitch:
                            break
                        l,t,r,b=old["box"]
                        if cursor<r and cursor+a.shape[1]>l and y<b and y+len(a)>t:
                            overlap=np.asarray(im.crop((cursor,y,cursor+a.shape[1],y+len(a))).convert("L"))<145
                            if (overlap & (a>85)).any():
                                y=b+2
                                events.append("lower-to-clear")
                                if y+up-base>pitch*.17 or y+len(a)>4344:
                                    raise ValueError(f"Collision at {k} after {old}; reduce size or insert a blank line")
                im.paste(color,(cursor,y,cursor+a.shape[1],y+len(a)),Image.fromarray(a))
                self.trace.append(dict(token=k[1:] if k.startswith("@") and len(k)>1 else k,variant=idx,page=len(pages),
                    base=base,box=[cursor,y,cursor+a.shape[1],y+len(a)],events=events))
                latin=k.lstrip("@").isascii()
                gap=3 if latin else 7
                delta=offsets[j]*9
                cursor+=a.shape[1]+max(1,round((gap+delta+self.rng.uniform(-1,1))*size))
            used="".join(t["token"] for t in self.trace[start:])
            if re.sub(r"\s","",text)!=re.sub(r"\s","",used):
                raise ValueError("Lost text: "+text)
        if not pages or not self.trace:
            raise ValueError("No text")
        for i,page in enumerate(pages):
            page.save(out/f"page-{i+1:02}.png")
        pages[0].save(out/"pages.pdf",save_all=True,append_images=pages[1:],resolution=371.6,quality=97)
        (out/"audit.json").write_text(json.dumps({"pages":len(pages),"review":sorted(self.generated),
                         "tokens":self.trace},ensure_ascii=False,indent=1),encoding="utf8")


class NeuralWriter(Writer):
    """Share page geometry only. Never open the reference bank in this mode."""
    def __init__(self, folder, seed):
        from line_ink import LineInk
        from collections import deque
        torch.set_num_threads(3)
        ck=torch.load(folder/"line.pt",map_location="cpu",weights_only=True)
        self.choices=ck["choices"]
        self.starts=ck.get("starts")
        if self.starts:
            from detail import DetailInk
            self.net=DetailInk(len(ck["state"]["code.weight"]))
            self.stroke_width=ck["report"]["stroke_width"]
            self.scores=ck["report"]["reconstruction"]
        else:
            self.chars=ck["chars"]
            self.net=LineInk(len(self.chars))
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self.limits=ck["limits"]
        self.preferred={}
        self.aux=set(ck["report"]["auxiliary"])
        self.generated=set()
        self.tiles=deque()
        self.rng=np.random.default_rng(seed)
        self.page={}
        self.rhythm={}
        self.repair=None
        self.bank={}
        self.trace=[]
        self.counts=Counter()

    @torch.no_grad()
    def tokens(self,text):
        from line_ink import segment,canonical,SUPER,SYMBOLS
        keys=list(segment(text,self.choices))
        missing={k for k in keys if not k.isspace() and canonical(k) not in self.choices}
        if missing:
            raise ValueError("No trained token for "+repr(sorted(missing))+"; add examples and retrain")
        if self.starts:
            from detail import decode
            return decode(self,keys)
        seq,variants,blocks=[" "],[0],[]
        for k in keys:
            if k.isspace():
                seq.append(" ")
                variants.append(0)
                continue
            label=canonical(k)
            options=self.choices[label]
            variant=self.preferred.get(label,options[self.counts[label]%len(options)]%5)
            if type(variant)!=int or not 0<=variant<self.limits[label]:
                raise ValueError("Unknown variant for "+label)
            if len(label)>1:
                variant+=5
            self.counts[label]+=1
            blocks.append((k,len(seq),variant))
            seq.extend(label)
            variants.extend([variant]*len(k))
        seq.append(" ")
        variants.append(0)
        ids=torch.tensor([[self.chars.index(c) for c in seq]])
        line=self.net(ids,torch.tensor([variants])).sigmoid()[0,0].numpy()
        for k,i,variant in blocks:
            g=line[:,32*i:32*(i+len(k))]
            events=["line-decoder"]
            if canonical(k) in self.aux:
                self.generated.add(k)
                events.append("auxiliary-review")
            peak=float(np.percentile(g[g>.08],88)) if (g>.08).any() else 0.
            if peak<.15:
                raise ValueError("Weak prediction: "+k)
            if peak<.82:
                g=g*min(1.8,.91/peak)
                events.append("low-contrast")
            a=np.uint8(255*np.clip((g-.025)*1.1,0,1))
            if len(k)>1:
                for col in range(len(k)):
                    region=a[:,col*32:(col+1)*32]
                    peak=np.percentile(region,96)
                    if 48<peak<188:
                        region[:]=np.minimum(255,region.astype(float)*min(1.55,215/peak))
                        events.append("faint-slot")
            if (a>70).sum()<5:
                raise ValueError("Empty prediction: "+k)
            a,_=crop(a)
            if a.mean()>97 and min(a.shape)>8 and k not in SYMBOLS:
                a=cv.addWeighted(a,.77,cv.erode(a,np.ones((3,3),np.uint8)),.23,0)
                events.append("heavy-slot")
            self.tiles.append((a,variant,events))
        return ["@"+k if len(k)>1 else k for k in keys]

    def sample(self,key,scale,trend):
        from line_ink import SUPER
        a,v,events=self.tiles.popleft()
        if self.starts:
            from detail import render_detail
            return render_detail(key, a, v, events, scale, self.stroke_width)
        scale*=3
        factor=.62 if key in SUPER else .92 if key.isascii() else 1.02
        dy=-14 if key in SUPER else 12 if key in "，。、,.;；" else 4 if key in "gjpqy" else 0
        a=resize(a,a.shape[1]*factor*scale,len(a)*factor*scale)
        if key in "=+−-|()":
            a=np.pad(a,((0,0),(round(scale),round(scale))))
        return a,round(len(a)/2+(14-dy)*scale),v,events


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["scan","fit","train","write","learn-lines","generate"])
    p.add_argument("folder",type=Path)
    p.add_argument("--input",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--guide",type=Path)
    p.add_argument("--variants",type=Path)
    p.add_argument("--seed",type=int,default=744)
    p.add_argument("--steps",type=int,default=None)
    a=p.parse_args()
    if a.steps is not None and a.steps<1:
        p.error("Use a positive step count")
    if a.action=="scan":
        if not a.input:
            p.error("scan requires --input")
        scan(a.input,a.folder)
    elif a.action in ("learn-lines","generate"):
        from line_ink import fit_line
        if not a.input:
            p.error("Supply the target text using --input")
        lines=read(a.input) if a.input.suffix==".json" else a.input.read_text(encoding="utf-8-sig").splitlines()
        if a.action=="learn-lines":
            fit_line(a.folder,lines,a.guide,a.steps or 3200,a.seed)
        else:
            if not a.out:
                p.error("generate requires --out")
            writer=NeuralWriter(a.folder,a.seed)
            if a.variants:
                writer.preferred=read(a.variants)
                if not isinstance(writer.preferred,dict) or set(writer.preferred)-set(writer.choices):
                    raise ValueError("Unknown preferred tokens")
            writer.write(lines,a.out)
    elif a.action=="train":
        import subprocess
        import sys
        if not a.guide:
            p.error("train requires --guide and a positive step count")
        if not (a.folder/"samples.csv").exists():
            prepare(a.folder,a.guide)
        for task in ("repair","shape"):
            subprocess.run([sys.executable,"-B",str(Path(__file__).with_name("train.py")),
                            str(a.folder/"samples.csv"),str(a.folder/task),"--task",task,
                            "--steps",str(a.steps or 500),"--seed",str(a.seed)],check=True)
        print(fit(a.folder))
    elif a.action=="fit":
        print(fit(a.folder))
    else:
        if not a.input or not a.out:
            p.error("write requires --input and --out")
        lines=read(a.input) if a.input.suffix==".json" else a.input.read_text(encoding="utf-8-sig").splitlines()
        Writer(a.folder,a.guide,a.seed).write(lines,a.out)


if __name__=="__main__":
    main()
