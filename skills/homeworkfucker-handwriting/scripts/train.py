"""Train on a UTF-8 CSV of annotated ink crops. Run separately for each writer."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
import torch,torch.nn as nn,torch.nn.functional as F
class Repair(nn.Module):
 def __init__(self):
  super().__init__()
  self.style=nn.Sequential(nn.Conv2d(1,8,5,2,2),nn.SiLU(),nn.Conv2d(8,8,3,2,1),nn.SiLU(),nn.AdaptiveAvgPool2d(1))
  self.local=nn.Sequential(nn.Conv2d(1,20,3,padding=1),nn.SiLU(),nn.Conv2d(20,20,3,padding=1),nn.SiLU())
  self.dec=nn.Sequential(nn.Conv2d(28,24,3,padding=2,dilation=2),nn.SiLU(),nn.Conv2d(24,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,2,1))
 def forward(self,x,w,ref):
  s=self.style(ref.flatten(0,1)).view(len(ref),-1,8,1,1).mean(1)[w].expand(-1,-1,*x.shape[-2:])
  r,m=self.dec(torch.cat([self.local(x),s],1)).chunk(2,1)
  return r,m
def damage(t,mode):
 q=mode[:,None,None,None]
 a=F.max_pool2d((torch.rand_like(t)<.007).float(),3,1,1)
 b=F.max_pool2d(((torch.rand_like(t)<.025)&(t>.5)).float(),5,1,2)
 x=t*(1-a*((q==1)|(q==3)))
 x=torch.maximum(x,.85*b*((q==2)|(q==3)))
 return torch.where(q==3,.52*x+.48*F.avg_pool2d(x,3,1,1),x)
def score(z,t):
 a=z>.5;b=t>.5
 return ((a&b).sum((1,2,3))/(a|b).sum((1,2,3)).clamp_min(1))
def render(x,r,m,k):return torch.where(m.sigmoid()>k,r.sigmoid(),x)
class Shape(nn.Module):
 def __init__(self):
  super().__init__()
  self.enc=nn.Sequential(nn.Conv2d(1,12,5,2,2),nn.SiLU(),nn.Conv2d(12,16,3,2,1),nn.SiLU())
  self.style=nn.Sequential(nn.Conv2d(1,8,5,2,2),nn.SiLU(),nn.Conv2d(8,8,5,2,2),nn.SiLU(),nn.AdaptiveAvgPool2d(1))
  self.flow=nn.Sequential(nn.Conv2d(26,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,2,3,padding=1))
  self.flow[-1].weight.data.zero_();self.flow[-1].bias.data.zero_()
 def forward(self,x,w,ref):
  grid=F.affine_grid(torch.eye(2,3,device=x.device)[None].expand(len(x),-1,-1),x.shape,align_corners=False)
  st=self.style(ref.flatten(0,1)).reshape(len(ref),-1,8,1,1).mean(1)[w]
  d=self.flow(torch.cat([self.enc(x),st.expand(-1,-1,12,12),grid[:,::4,::4].permute(0,3,1,2)],1))
  d=.29*F.interpolate(F.avg_pool2d(d,3,1,1),size=48,mode='bilinear',align_corners=False).tanh()
  return F.grid_sample(x,grid+d.permute(0,2,3,1),align_corners=False),d

def ink(p):
 with Image.open(p) as im:
  im=ImageOps.exif_transpose(im).convert('RGBA')
  im=Image.alpha_composite(Image.new('RGBA',im.size,'white'),im).convert('L')
  im=ImageOps.invert(im)
  box=im.point(lambda x:255 if x>110 else 0).getbbox()
  if not box:raise ValueError(f'Empty crop {p}')
  im=ImageOps.contain(im.crop(box),(38,38))
  canvas=Image.new('L',(48,48))
  canvas.paste(im,((48-im.width)//2,(48-im.height)//2))
  a=np.asarray(canvas,dtype=np.float32)/255
  if (a>.5).sum()<5:raise ValueError(f'Unusable crop {p}')
  return torch.from_numpy(a)[None]
def run(a):
 torch.manual_seed(a.seed);torch.set_num_threads(3)
 device='cuda' if torch.cuda.is_available() else 'cpu'
 with a.csv.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 if not rows or len({r['writer'] for r in rows})!=1:raise ValueError('Use one writer per manifest')
 shape=a.task=='shape'
 seen={};targets=[];inputs=[]
 for r in rows:
  if not all(r[k].strip() for k in ['writer','label','parent','path','split']):raise ValueError('Empty required field')
  g=ink(a.csv.parent/r['path']);targets.append(g)
  if shape:
   if not r.get('guide','').strip():raise ValueError('Missing independent guide')
   guide=ink(a.csv.parent/r['guide'])
   if torch.equal(guide,g):raise ValueError('Guide matches target')
   inputs.append(guide)
  if r['split'] not in ('train','val','test'):raise ValueError('Unknown split')
  for key in [('parent',r['parent']),('label',r['label']),('pixels',hashlib.sha256(g.numpy().tobytes()).hexdigest())]:
   if seen.setdefault(key,r['split'])!=r['split']:raise ValueError('Split leakage: '+str(key))
 tr,va,te=[[i for i,r in enumerate(rows) if r['split']==part] for part in ['train','val','test']]
 if not all([tr,va,te]) or a.steps<1:raise ValueError('Need train, val, test and positive steps')
 a.out.mkdir(parents=True,exist_ok=False)
 T=torch.stack(targets).to(device);X=torch.stack(inputs).to(device) if shape else None
 ref=T[tr[:12]][None]
 net=(Shape() if shape else Repair()).to(device)
 opt=torch.optim.AdamW(net.parameters(),lr=.002)
 def predict(x):return net(x,torch.zeros(len(x),dtype=torch.long,device=device),ref)
 def cases(ids):
  z=T[ids]
  if shape:return X[ids],z
  return torch.cat([damage(z,torch.full((len(ids),),m,device=device)) for m in range(4)]),z.repeat(4,1,1,1)
 @torch.no_grad()
 def evaluate(case,k):
  x,t=case
  r,m=[torch.cat(v) for v in zip(*[predict(chunk) for chunk in x.split(32)])]
  y=r if shape else render(x,r,m,k)
  return score(y,t),y
 val=cases(va);best=-1.
 for step in range(1,a.steps+1):
  ids=[tr[i] for i in torch.randint(len(tr),(16,)).tolist()];t=T[ids]
  if shape:
   y,d=predict(X[ids])
   loss=.65*d.square().mean()+3*(d[:,:,1:]-d[:,:,:-1]).square().mean()+3*(d[:,:,:,1:]-d[:,:,:,:-1]).square().mean()
   for n in (1,5,11):
    u,v=[F.avg_pool2d(b,n,1,n//2) for b in (y,t)]
    loss+=1-2*(u*v).sum()/(u.square().sum()+v.square().sum()+1e-6)
  else:
   x=damage(t,torch.randint(4,(len(t),),device=device))
   r,m=predict(x);bad=((t>.5)!=(x>.5)).float()
   bce=lambda z,b:((1+4*bad)*F.binary_cross_entropy_with_logits(z,b,reduction='none')).mean()
   loss=bce(r,t)+.35*bce(m,bad)
  opt.zero_grad();loss.backward();opt.step()
  if step%max(1,a.steps//10)==0 or step==a.steps:
   for k in ([0.] if shape else [.45,.75,.9,1.]):
    s,_=evaluate(val,k);metric=float(s.mean() if shape else s.mean()-.5*(1-s[:len(va)].mean()))
    if metric>best:
     best=metric
     torch.save(dict(task=a.task,state=net.state_dict(),ref=ref.cpu(),threshold=k,step=step,seed=a.seed),a.out/'model.pt')
 ck=torch.load(a.out/'model.pt',map_location=device,weights_only=True);net.load_state_dict(ck['state'])
 torch.manual_seed(a.seed+1)
 x,t=cases(te);s,y=evaluate((x,t),ck['threshold']);base=score(x,t)
 names=['guide'] if shape else ['clean','erase','thick','mixed']
 with (a.out/'test.csv').open('w',encoding='utf-8-sig',newline='') as f:
  cw=csv.writer(f);cw.writerow(['condition','manifest_row','before','after'])
  for j in range(len(s)):cw.writerow([names[j//len(te)],te[j%len(te)]+2,float(base[j]),float(s[j])])
 grid=torch.cat([x,y,t],3)[:,0].reshape(-1,144)
 Image.fromarray((255*(1-grid.cpu().numpy())).astype('uint8')).save(a.out/'test.png')
 info=dict(task=a.task,device=device,step=ck['step'],threshold=ck['threshold'],counts=list(map(len,[tr,va,te])),seed=a.seed,
           scores={n:[float(v.mean()) for v in pair] for n,pair in zip(names,zip(base.split(len(te)),s.split(len(te))))})
 (a.out/'metrics.json').write_text(json.dumps(info,indent=2),encoding='utf8');print(info)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('csv',type=Path);p.add_argument('out',type=Path)
 p.add_argument('--task',choices=['repair','shape'],default='repair');p.add_argument('--steps',type=int,default=500);p.add_argument('--seed',type=int,default=744)
 run(p.parse_args())
