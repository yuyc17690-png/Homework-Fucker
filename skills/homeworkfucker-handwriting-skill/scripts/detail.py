"""High-resolution line decoder. Each observed writing has its own sequence of slot IDs."""
import json
import random
import numpy as np
import cv2 as cv
import torch
from torch import nn
from torch.nn import functional as F

from line_ink import label_size


class DetailInk(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.code = nn.Embedding(count, 192)
        self.seed = nn.Sequential(nn.Linear(192, 384), nn.SiLU(), nn.Linear(384, 48*64))
        self.decode = nn.Sequential(
            nn.Conv2d(48, 96, 3, padding=1), nn.SiLU(),
            nn.Conv2d(96, 128, 3, padding=1), nn.PixelShuffle(2), nn.SiLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.PixelShuffle(2), nn.SiLU(),
            nn.Conv2d(16, 4, 3, padding=1), nn.PixelShuffle(2))

    def forward(self, ids):
        b, n = ids.shape
        x = self.seed(self.code(ids)).reshape(b, n, 48, 8, 8)
        return self.decode(x.permute(0, 2, 3, 1, 4).reshape(b, 48, 8, n*8))[:, 0]


def han(s):
    return all('\u3400' <= c <= '\u9fff' for c in s)


def target(s, im):
    a = np.asarray(im, dtype=np.float32)/255
    peak = cv.dilate(a, np.ones((5, 5), np.uint8))
    a = np.clip(a*(1.05/np.maximum(peak, .52))**.78, 0, 1)
    if han(s):
        factor = min(54/im.height, (64*len(s)-6)/im.width)
        w, h = max(1, round(im.width*factor)), max(1, round(im.height*factor))
    else:
        w, h = (min(64*len(s)-4, 2*z) for z in label_size(s, im))
        h = min(h, 58)
    # Preserve the full phrase through resampling. No skeleton reconstruction.
    tile = np.zeros((64, 64*len(s)), np.float32)
    x, y = (tile.shape[1]-w)//2, (64-h)//2
    tile[y:y+h, x:x+w] = cv.resize(a, (w, h), interpolation=cv.INTER_AREA)
    return tile


def train_detail(folder, samples, aux, steps, seed, device):
    tiles = [np.zeros((64, 64), np.float32)]
    rows, singles, starts, widths = [], [], {}, []
    for s, images in samples.items():
        starts[s] = []
        for im in images:
            a = target(s, im)
            if han(s) and len(s)==1 and s not in aux:
                widths.append(width_px(a)*98/54)
            j = len(tiles)
            starts[s].append(j)
            tiles.extend(np.hsplit(a, len(s)))
            rows.append((s, j))
            if len(s) == 1:
                singles.append(j)
    if len(singles) <= len(aux):
        raise ValueError("Need genuine individual ink samples")
    rng = random.Random(seed)
    model = DetailInk(len(tiles)).to(device)
    ref = torch.tensor(np.stack(tiles), device=device)
    solo = torch.tensor(singles, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00012)
    examples = []
    for s, j in rows:
        for offset in range(7-len(s)):
            examples.append([0]*offset + list(range(j, j+len(s))) + [0]*(6-offset-len(s)))
    examples = torch.tensor(examples, device=device)
    phrases = [i for i, row in enumerate(examples.tolist()) if sum(bool(k) for k in row)>1]
    for _ in range(steps):
        # Keep short phrases intact and teach unrelated neighbours separately.
        chosen = rng.choices(phrases or range(len(examples)), k=4)
        chosen += rng.choices(range(len(examples)), k=3)
        ids = torch.cat([examples[chosen], solo[torch.randint(len(solo), (6, 6), device=device)]])
        y = ref[ids].transpose(1, 2).reshape(-1, 64, 384)
        logits = model(ids)
        error = logits.sigmoid()-y
        loss = (error.square()*(1+3*y)).mean() + .08*error.abs().mean()
        loss = loss + .12*F.binary_cross_entropy_with_logits(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()

    choices, scores = {}, {}
    with torch.no_grad():
        for s, indices in starts.items():
            ids = torch.tensor([[0, *range(j, j+len(s)), 0] for j in indices], device=device)
            pred = model(ids).sigmoid()[:, :, 64:-64]
            actual = ref[ids[:, 1:-1]].transpose(1, 2).reshape_as(pred)
            dice = 2*(pred*actual).sum((1, 2))/((pred.square()+actual.square()).sum((1, 2))+1e-6)
            scores[s] = dice.tolist()
            choices[s] = [i for i in sorted(range(len(indices)), key=scores[s].__getitem__, reverse=True)
                          if scores[s][i] >= max(scores[s])-.08]
    # Use a bounded writer median. Soft edges widen masks relative to the dark core.
    width = float(np.clip(.72*np.median(widths), 3.5, 5.8)) if widths else 4.4
    report = dict(stroke_width=width, steps=steps, seed=seed, device=device, individuals=len(singles),
                  phrases=len(rows)-len(singles), auxiliary=aux, training_loss=float(loss.detach()),
                  decoder="detail64", reconstruction=scores)
    torch.save(dict(state=model.cpu().state_dict(), starts=starts, choices=choices,
                    limits={s:len(v) for s,v in starts.items()}, report=report), folder/"line.pt")
    (folder/"line.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print("detail64", len(rows), "samples, auxiliary:", aux)


def decode(writer, keys):
    from line_ink import canonical
    seq, blocks = [0], []
    for k in keys:
        if k.isspace():
            seq.append(0)
            continue
        label = canonical(k)
        options = writer.choices[label]
        v = writer.preferred.get(label, options[writer.counts[label] % len(options)])
        if type(v) is not int or not 0 <= v < writer.limits[label]:
            raise ValueError("Unknown variant for "+label)
        writer.counts[label] += 1
        offset = writer.starts[label][v]
        blocks.append((k, len(seq), v, writer.counts[label] > len(options)))
        seq.extend(range(offset, offset+len(k)))
    seq.append(0)
    strip = writer.net(torch.tensor([seq])).sigmoid()[0].numpy()
    for k, j, v, repeated in blocks:
        label = canonical(k)
        events = ["line-decoder", "detail64"]
        if label in writer.aux:
            writer.generated.add(k)
            events.append("auxiliary-review")
        if writer.scores[label][v] < .88:
            events.append("weak-reconstruction-review")
        if repeated:
            events.append("reused-variant")
        a = strip[:, j*64:(j+len(k))*64]
        if any(part.max() < .35 for part in np.hsplit(a, len(k))):
            raise ValueError("Weak slot in "+k)
        y, x = np.where(a > .34)
        if x.min()==0 or x.max()==a.shape[1]-1 or y.min()==0 or y.max()==63:
            events.append("edge-review")
        a = a[max(0,y.min()-1):y.max()+2, max(0,x.min()-1):x.max()+2]
        writer.tiles.append((a, v, events))
    return ["@"+k if len(k)>1 else k for k in keys]


def width_px(a):
    mask = np.uint8(a > .50)
    contours = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
    return 2*mask.sum()/max(1., sum(cv.arcLength(c, True) for c in contours))


def balance(a, target_width, events):
    # Bounded local gain preserves light strokes. Never draw unsupported links.
    a = np.clip(a, 0, 1)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    peak = cv.dilate(a, np.ones((7,7), np.uint8))
    local = cv.GaussianBlur(a, (13, 13), 2.35)
    # Suppress diffuse background without clipping isolated high-contrast dots.
    a = np.clip((a-.11-.48*local)/np.maximum(.35, peak-.20-.34*local), 0, 1)
    a = a*a*(3-2*a)
    _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(a>.13))
    small = stats[:, cv.CC_STAT_AREA] < max(3, .85*target_width**2)
    small[0] = False
    strong = np.zeros(len(stats), bool)
    strong[labels[a>.94]] = True
    a[(small & ~strong)[labels]] = 0
    closed = cv.morphologyEx(a, cv.MORPH_CLOSE, kernel)
    a = np.where(a>.15, np.maximum(a, .78*closed), a)
    topology, regions = cv.connectedComponents(np.uint8(a>.5))
    original = a
    before = width_px(a)
    if before < .6*target_width or before > 1.5*target_width:
        events.append("weight-review")
    for _ in range(3):
        delta = target_width-width_px(a)
        if abs(delta) < .18:
            break
        if delta > 0:
            a = a + min(.62, delta*.42)*(cv.dilate(a,kernel)-a)
        else:
            core = cv.erode(a,kernel)
            # Thin broad regions only. Retain a minimum response on thin stems.
            safe = np.minimum(a, .54)*(cv.dilate(core,kernel)<.52)
            a = np.maximum(safe, a-min(.55, -delta*.44)*(a-core))
    # Check correspondence, including a simultaneous split and merge with unchanged count.
    count, after = cv.connectedComponents(np.uint8(a>.5))
    pairs = np.unique(regions.astype(np.int64)*count + after)
    pairs = pairs[(pairs//count>0) & (pairs%count>0)]
    lost = np.bincount(pairs//count, minlength=topology) != 1
    merged = np.bincount(pairs%count, minlength=count) != 1
    lost[0] = merged[0] = False
    if lost.any() or merged.any():
        events.append("connectivity-review")
        affected = lost[regions] | merged[after]
        restore = cv.dilate(np.uint8(affected), kernel, iterations=2)>0
        a[restore] = original[restore]
    events.append(f"width:{before:.2f}->{width_px(a):.2f}")
    return a


def render_detail(key, a, variant, events, scale, stroke_width):
    from line_ink import SUPER
    k = key[1:] if len(key)>1 else key
    h, w = a.shape
    if han(k):
        # One transform per intact phrase. Avoid expanding short horizontals to full height.
        height = 98*(h/54)**.65
        width = np.clip(height*w/h, 42*len(k), 97*len(k))
        if h < w/len(k)*.32:
            width, height = 75*len(k), 75*len(k)*h/w
        up = height+2 if height>58 else 49+height/2
    else:
        factor = .93 if k in SUPER else 1.42
        width, height = w*factor, h*factor
        up = height/2 + (84 if k in SUPER else 10 if k in '，。、,.;；' else 78 if k in '“”' else 42)
    a = cv.resize(a, (max(1, round(width*scale)),max(1, round(height*scale))),
                  interpolation=cv.INTER_CUBIC)
    if han(k):
        a = balance(a, stroke_width*scale, events)
    if a.max() < .35:
        raise ValueError("Empty ink after rendering "+k)
    return np.uint8(np.clip(a,0,1)*255), round(up*scale), variant, events
