"""Fine-tune Reader V5 so that voids in the papyrus stop reading as ink, without losing real ink.

  python v5_voids.py train --arm voids   --seed 1 --data DIR --ckpt reader-v5.pt --out runs/a1s1
  python v5_voids.py train --arm control --seed 1 --data DIR --ckpt reader-v5.pt --out runs/a0s1
  python v5_voids.py eval  --data DIR --ckpt reader-v5.pt --models runs/a1s1/last.pt runs/a0s1/last.pt

Design
  * Paired patches: the frozen Reader V5 reads the untouched patch, the student reads the edited one.
    Outside the edits the student must give what the frozen reader gave (distillation in logits).
  * Four kinds of paste share the same masks, borders and depths, so that "something was pasted" says
    nothing about ink: void on blank -> blank; papyrus on blank -> blank; real ink on blank -> ink;
    void on ink -> unchanged reading.
  * With --second the frozen reading is the joint logit of two readers of different build, and the student,
    still a plain Reader V5 network, learns to give it alone (distillation of an ensemble).
  * The control arm is identical except that every void is filled with papyrus instead of air.
  * Reader V5 was trained with soft targets: blank papyrus sits near p = 0.25, not 0. Targets here are
    0.75 / 0.25. Pushing voids to 0 would move the whole scale and cost ink.

Data: folders with layers.zarr (21, H, W) uint8 and labels/style_A.png (0 blank, 1 ink, 2 ignore, 255 hole),
the layout of vincentl065/herculaneum-ink-labels; or r44 pairs, --r44 ROOT (sv/ and labels/).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import zarr
from scipy import ndimage as ndi

from reader_v5.infer import _amp, normalise
from reader_v5.network import LAYERS, PlanarReader, load_reader

S = 96                       # paste window, px
WIN = 1536                   # largest piece kept in memory, px
MID = LAYERS // 2
INK, BLANK = 0.75, 0.25      # soft targets, the scale Reader V5 already uses
HELD_OUT = ("PHerc0841", "PHerc1447", "PHerc0306B", "PHerc0846B", "PHerc0211", "PHerc1203")

# ------------------------------------------------------------------ data


class Piece:
    def __init__(self, name, scroll, stack, label):
        self.name, self.scroll, self.stack, self.label = name, scroll, stack, label
        v = stack[:, ::4, ::4]
        v = v[v > 0]
        h = np.bincount(v, minlength=256).astype(float)
        h = ndi.gaussian_filter1d(h, 3)
        lo = int(np.argmax(h[15:75])) + 15                         # air peak
        hi = int(np.argmax(h[85:220])) + 85                        # papyrus peak
        self.t_air = lo + 0.4 * (hi - lo)
        self.q_air = np.percentile(v[v < self.t_air], np.linspace(0, 100, 33)) if (v < self.t_air).any() else np.full(33, lo)
        self.q_pap = np.percentile(v[v >= self.t_air], np.linspace(0, 100, 33))


def best_windows(lab, n):
    """Up to n disjoint windows with the most labelled ink, then the most labelled blank."""
    h, w = lab.shape
    c = []
    for y in range(0, max(1, h - 256), WIN):
        for x in range(0, max(1, w - 256), WIN):
            l = lab[y : y + WIN : 4, x : x + WIN : 4]
            if (l <= 1).any():
                c.append((int((l == 1).sum()) * 5 + int((l == 0).sum()), y, x))
    return [(y, x) for _, y, x in sorted(c, reverse=True)[:n]]


def load_pieces(root: Path | None, r44: Path | None, keep=None, exclude=(), allow_held_out=False, windows=2) -> list[Piece]:
    out = []
    if root:
        for z in sorted(root.glob("**/layers.zarr")):
            d = z.parent
            scroll = d.relative_to(root).parts[0]
            lab = cv2.imread(str(d / "labels/style_A.png"), cv2.IMREAD_UNCHANGED)
            out.append((d.name, scroll, z, lab))
    if r44:
        for z in sorted((r44 / "sv").glob("*/*/sv.zarr")):
            seg, scroll = z.parent.name, z.parent.parent.name
            lr = r44 / "labels" / scroll / seg
            ink = zarr.open(str(lr / f"{seg}_inklabels.zarr"), mode="r")
            sup = zarr.open(str(lr / f"{seg}_supervision_mask.zarr"), mode="r")
            ink, sup = (a["0"] if hasattr(a, "keys") else a for a in (ink, sup))
            j = next((j for j in sorted(range(sup.shape[0]), key=lambda j: abs(j - sup.shape[0] // 2)) if np.any(sup[j])), None)
            if j is None:
                print(f"{seg}: no labelled plane, skipped", flush=True)
                continue
            ink, sup = ink[j] > 0, sup[j] > 0
            lab = np.full(ink.shape, 2, np.uint8)
            lab[sup] = 0
            lab[sup & ink] = 1
            out.append((seg, scroll if scroll.startswith("PHerc") else "PHerc" + scroll, z, lab))
    pieces = []
    for name, scroll, z, lab in out:
        if any(e in name for e in exclude):
            continue
        if not allow_held_out and scroll.startswith(HELD_OUT):
            raise SystemExit(f"{scroll} is a held-out scroll and must not be used for training: {name}")
        if keep and not any(scroll.startswith(k) for k in keep):
            continue
        v = zarr.open(str(z), mode="r")
        v = v["0"] if hasattr(v, "keys") else v
        if v.shape[0] < LAYERS or v.shape[1:] != lab.shape:
            raise SystemExit(f"{name}: volume {v.shape}, labels {lab.shape}; at least {LAYERS} layers and equal H, W are needed")
        k = (v.shape[0] - LAYERS) // 2
        for y, x in best_windows(lab, windows):                  # only these windows are read from disk
            box = np.s_[y : y + WIN, x : x + WIN]
            s = np.asarray(v[(slice(k, k + LAYERS), *box)])
            if (s > 0).mean() > 0.05:
                pieces.append(Piece(f"{name}@{y},{x}", scroll, s, lab[box].copy()))
    print(f"{len(pieces)} windows, {sum(p.stack.nbytes for p in pieces) / 2**30:.1f} GiB", flush=True)
    return pieces


def crop(rng, p: Piece, size: int):
    """Random crop with the usual turns and mirrors. Prefers places with some papyrus and labels."""
    h, w = p.label.shape
    for _ in range(20):
        y, x = int(rng.integers(0, max(1, h - size + 1))), int(rng.integers(0, max(1, w - size + 1)))
        l = p.label[y : y + size, x : x + size]
        if (l <= 1).mean() > 0.15:
            break
    s = p.stack[:, y : y + size, x : x + size]
    py, px = size - l.shape[0], size - l.shape[1]
    if py or px:
        s = np.pad(s, ((0, 0), (0, py), (0, px)))
        l = np.pad(l, ((0, py), (0, px)), constant_values=255)
    k = int(rng.integers(4))
    s, l = np.rot90(s, k, (1, 2)), np.rot90(l, k)
    if rng.random() < 0.5:
        s, l = s[:, :, ::-1], l[:, ::-1]
    return np.ascontiguousarray(s).astype(np.float32), np.ascontiguousarray(l)


# ------------------------------------------------------------------ pastes


def find_site(rng, label, want: str, used, tries=60):
    h, w = label.shape
    for _ in range(tries):
        y, x = int(rng.integers(0, h - S + 1)), int(rng.integers(0, w - S + 1))
        if any(abs(y - a) < S + 16 and abs(x - b) < S + 16 for a, b in used):
            continue
        l = label[y : y + S, x : x + S]
        ink, blank = (l == 1).mean(), (l == 0).mean()
        if want == "blank" and ink == 0 and blank > 0.6:
            return y, x
        if want == "ink" and 0.12 < ink < 0.8:
            return y, x
    return None


def donor_window(rng, pieces, want, tries=30):
    for _ in range(tries):
        p = pieces[int(rng.integers(len(pieces)))]
        at = find_site(rng, p.label, want, [], tries=20)
        if at:
            y, x = at
            return p, p.stack[:, y : y + S, x : x + S].astype(np.float32), p.label[y : y + S, x : x + S]
    return None


def void_shape(rng, pieces):
    """2D void outline: half taken from real air in another place, half a thresholded random field."""
    if rng.random() < 0.5:
        for _ in range(12):
            p = pieces[int(rng.integers(len(pieces)))]
            h, w = p.label.shape
            y, x = int(rng.integers(0, h - S + 1)), int(rng.integers(0, w - S + 1))
            k = int(rng.integers(MID - 2, MID + 3))
            win = p.stack[k, y : y + S, x : x + S]
            m = (win > 0) & (ndi.gaussian_filter(win.astype(np.float32), 1) < p.t_air)
            if 0.12 < m.mean() < 0.65:
                return ndi.binary_opening(m, iterations=1)
    f = ndi.gaussian_filter(rng.standard_normal((S, S)), float(rng.choice([2, 4, 8, 16])))
    return f >= np.quantile(f, 1 - rng.uniform(0.15, 0.7))


def smooth_fill(v, bad, level):
    """Replace the bad voxels by a smooth continuation of the good ones (level where there is none near)."""
    w = ndi.gaussian_filter((~bad).astype(np.float32), (1, 4, 4))
    f = ndi.gaussian_filter(np.where(bad, 0, v).astype(np.float32), (1, 4, 4))
    near = np.where(w > 0.02, f / np.maximum(w, 0.02), level)
    return np.where(bad, near, v).astype(np.float32)


def real_fill(rng, pieces, receiver, n, air: bool, tries=40):
    """n layers of real air (or real papyrus) from another place, carried to the grey levels of the receiver.

    Real voxels keep the texture of the scan. Synthetic noise looked wrong by eye, and a reader could learn to
    recognise the noise instead of the void.
    """
    best = None
    for _ in range(tries):
        p = pieces[int(rng.integers(len(pieces)))]
        h, w = p.label.shape
        y, x, k = int(rng.integers(0, h - S + 1)), int(rng.integers(0, w - S + 1)), int(rng.integers(0, LAYERS - n + 1))
        lab = p.label[y : y + S, x : x + S]
        if not air and ((lab == 1).any() or (lab == 255).mean() > 0.1):
            continue
        v = p.stack[k : k + n, y : y + S, x : x + S]
        if (v[:, ::4, ::4] == 0).mean() > 0.02:
            continue
        good = ((v < p.t_air) if air else (v >= p.t_air)) & (v > 0)
        g = good.mean()
        if best is None or g > best[0]:
            best = (g, p, v.astype(np.float32), ~good)
        if g > 0.9:
            break
    if best is None or best[0] < 0.5:
        return None
    _, p, v, bad = best
    q, r = (p.q_air, receiver.q_air) if air else (p.q_pap, receiver.q_pap)
    v = smooth_fill(v, bad, float(q[16]))
    return np.interp(v, q, r).astype(np.float32)


def blend(stack, face, y, x, mask, values, depths, sigma):
    """Paste values (n, S, S) at the given depths from the face, with a soft border in the plane."""
    ok = np.zeros((S, S), np.float32)
    b = 6
    ok[b:-b, b:-b] = 1
    m = mask.astype(np.float32) * ok
    a = np.maximum(ndi.gaussian_filter(m, sigma), m) * (ndi.uniform_filter(ok, 3) > 0)
    sub, f = stack[:, y : y + S, x : x + S], face[y : y + S, x : x + S]
    real = stack[MID, y : y + S, x : x + S] > 0
    a = a * real
    for i, d in enumerate(depths):
        j = np.rint(f + d).astype(int)
        inside = (j >= 0) & (j < LAYERS)
        j = np.clip(j, 0, LAYERS - 1)[None]
        cur = np.take_along_axis(sub, j, 0)[0]
        aa = a * inside
        np.put_along_axis(sub, j, ((1 - aa) * cur + aa * values[i])[None], 0)
    return a > 0.5


KINDS = ("void_blank", "papyrus_blank", "ink_blank", "void_ink")


def paste(rng, stack, label, face, receiver, pieces, kind, arm, at=None, spec=None):
    """Edits stack in place. Returns (y, x, footprint, target) or None. target: 'blank', 'ink' or 'same'."""
    if at is None:
        return None
    y, x = at
    sigma = rng.uniform(0.5, 2.0)
    if kind == "ink_blank":
        got = donor_window(rng, pieces, "ink")
        if not got:
            return None
        p, win, lab = got
        m = ndi.binary_dilation(lab == 1, iterations=int(rng.integers(0, 6)))
        depths = np.arange(-4, 5)
        v = np.interp(win[MID - 4 : MID + 5], np.r_[p.q_air, p.q_pap], np.r_[receiver.q_air, receiver.q_pap])
        fp = blend(stack, face, y, x, m, v, depths, sigma)
        core = np.zeros_like(fp)
        core[:] = fp & (lab == 1)
        return y, x, core, "ink"
    # voids and papyrus plugs: same outlines and depths, on either side of the ink-bearing face or through it.
    # A third of the plugs on blank use letter outlines, the ink-free twins of the ink pastes.
    if kind == "papyrus_blank" and rng.random() < 0.34:
        got = donor_window(rng, pieces, "ink")
        m = got[2] == 1 if got else void_shape(rng, pieces)
        depths = np.arange(-4, 5)
    else:
        m = void_shape(rng, pieces)
        n, gap = int(rng.integers(2, 9)), int(rng.integers(1, 5))
        side = rng.choice([-1, 1])
        depths = side * np.arange(gap, gap + n)
        if kind != "void_ink" and rng.random() < 0.3:
            depths = np.arange(-5, 6)
    air = kind.startswith("void") and arm == "voids"
    v = real_fill(rng, pieces, receiver, len(depths), air)
    if v is None:
        return None
    fp = blend(stack, face, y, x, m, v, depths, sigma)
    return y, x, fp, ("same" if kind == "void_ink" else "blank")


def intensity(rng, s):
    zero = s <= 0
    s = (s - 90) * rng.uniform(0.85, 1.15) + 90 + rng.uniform(-10, 10)
    if rng.random() < 0.3:
        s = s + rng.normal(0, rng.uniform(1, 6), s.shape).astype(np.float32)
    s = np.clip(s, 1, 255)
    s[zero] = 0
    return s


# ------------------------------------------------------------------ training


def flat_face(size):
    return np.full((size, size), MID, np.float32)


def load_planar(path, device):
    """Argus V3, Reader V3 or a fine-tune of them. An EMA copy is preferred if the file holds one."""
    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    probe = "depth_fusion.features.0.weight"

    def states(o, name=""):
        if isinstance(o, dict):
            o = {str(k).replace("module.", "").replace("_orig_mod.", ""): v for k, v in o.items()}
            if probe in o:
                yield name, o
            else:
                for k, v in o.items():
                    yield from states(v, f"{name}/{k}")

    found = sorted(states(ck), key=lambda s: "ema" not in s[0].lower())
    if not found:
        raise SystemExit(f"{path}: no Reader V3 network inside")
    print("second teacher:", path, found[0][0], flush=True)
    m = PlanarReader()
    m.load_state_dict({k: found[0][1][k] for k in m.state_dict()}, strict=True)
    return m.float().eval().to(device).requires_grad_(False)


@torch.no_grad()
def teacher_read(teacher, x, device, second=None, w=0.0):
    with _amp(device):
        z, dz = teacher(x)
        z2 = second(x[:, :, 2:19]) if second is not None else None
    z = z.float()
    if z2 is not None:
        z = (1 - w) * z + w * z2.float()
    return z[:, 0], dz.float()[:, 0]


def by_scroll(pieces):
    g = {}
    for p in pieces:
        g.setdefault(p.scroll, []).append(p)
    return g


def make_batch(rng, groups, pieces, teacher, a, device, second=None):
    clean, labels, recv = [], [], []
    names = list(groups)
    for _ in range(a.batch):
        g = groups[names[int(rng.integers(len(names)))]]
        p = g[int(rng.integers(len(g)))]
        s, l = crop(rng, p, a.tile)
        clean.append(intensity(rng, s) if rng.random() < 0.5 else s)
        labels.append(l)
        recv.append(p)
    x0 = torch.from_numpy(np.stack([normalise(s) for s in clean])[:, None]).to(device)
    z0, dz = teacher_read(teacher, x0, device, second, a.w_second)
    # the auto-focus of the frozen reader says where the face is, so the pastes follow the sheet
    face = (MID + dz).cpu().numpy()
    edited, foot, target = [], [], []
    for s, l, f, p in zip(clean, labels, face, recv):
        e, fp, tg = s.copy(), np.zeros(l.shape, bool), np.full(l.shape, -1, np.float32)
        used = []
        if rng.random() < a.p_edit:
            for _ in range(a.sites):
                kind = str(rng.choice(KINDS, p=[0.35, 0.2, 0.3, 0.15]))
                at = find_site(rng, l, "ink" if kind == "void_ink" else "blank", used)
                r = paste(rng, e, l, f, p, pieces, kind, a.arm, at)
                if r is None:
                    continue
                y, x, m, t = r
                used.append((y, x))
                fp[y : y + S, x : x + S] = True                 # the frozen reading is not a target inside the window...
                w = tg[y : y + S, x : x + S]
                if t == "same":
                    fp[y : y + S, x : x + S] = False             # ...except where the reading must not change
                else:
                    w[m] = INK if t == "ink" else BLANK
        edited.append(e)
        foot.append(fp)
        target.append(tg)
    x1 = torch.from_numpy(np.stack([normalise(s) for s in edited])[:, None]).to(device)
    T = lambda v: torch.from_numpy(np.stack(v)).to(device)
    return x1, z0, T(labels), T(foot), T(target)


def losses(z, z0, label, foot, target, a):
    keep = (~foot) & (label != 255)
    right = ((label == 1) & (z0 > 0)) | ((label == 0) & (z0 < 0))
    w = keep.float() * (1 + a.focal * right.float())
    distil = (w * (z - z0) ** 2).sum() / w.sum().clamp(min=1)
    ink = keep & (label == 1)
    guard = F.relu(z0 - z)[ink].mean() if ink.any() else z.sum() * 0
    sup = keep & (label <= 1)
    tgt = torch.where(label == 1, INK, BLANK)
    bce = F.binary_cross_entropy_with_logits(z, tgt.to(z.dtype), reduction="none")
    floor = -(INK * math.log(INK) + BLANK * math.log(BLANK))     # entropy of the soft target
    replay = (bce[sup].mean() - floor) if sup.any() else z.sum() * 0
    parts = []
    for v in (INK, BLANK):                                       # ink and blank pastes weigh the same
        m = target == v
        if m.any():
            parts.append(F.binary_cross_entropy_with_logits(z[m], torch.full_like(z[m], v)) - floor)
    pasted = torch.stack(parts).mean() if parts else z.sum() * 0
    total = a.w_distil * distil + a.w_guard * guard + a.w_replay * replay + a.w_paste * pasted
    return total, dict(distil=distil.item(), guard=guard.item(), replay=replay.item(), pasted=pasted.item())


def save(model, src, path):
    ck = torch.load(src, map_location="cpu", weights_only=True)
    ck["state_dict"] = {k: v.detach().cpu().to(ck["state_dict"][k].dtype) for k, v in model.state_dict().items()}
    torch.save(ck, path)


def train(a):
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pieces = load_pieces(a.data, a.r44, a.scrolls, a.exclude, windows=a.windows)
    groups = by_scroll(pieces)
    print({k: len(v) for k, v in groups.items()}, flush=True)
    teacher = load_reader(a.ckpt, a.device).requires_grad_(False)
    second = load_planar(a.second, a.device) if a.second else None
    student = load_reader(a.ckpt, a.device).train()
    for p in student.parameters():
        p.requires_grad_(True)
    for af in (student.focus_volumetric, student.focus_planar):  # the auto-focus and side heads stay as released
        af.requires_grad_(False)
    ema = copy.deepcopy(student).eval().requires_grad_(False)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1, (i + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1, i / a.steps))))
    (out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))
    log, t0 = open(out / "log.jsonl", "w"), time.time()
    for step in range(1, a.steps + 1):
        x, z0, lab, foot, tgt = make_batch(rng, groups, pieces, teacher, a, a.device, second)
        with _amp(a.device):
            z = student(x)[0]
        loss, parts = losses(z.float()[:, 0], z0, lab, foot, tgt, a)
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            raise SystemExit(f"loss is not finite at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        d = min(a.ema, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, ps in zip(ema.parameters(), student.parameters()):
                pe.lerp_(ps, 1 - d)
        if step % a.log_every == 0 or step == 1:
            mem = torch.cuda.max_memory_allocated() / 2**30 if a.device == "cuda" else 0
            r = dict(step=step, loss=round(loss.item(), 4), s_per_step=round((time.time() - t0) / step, 3), gib=round(mem, 1),
                     **{k: round(v, 4) for k, v in parts.items()})
            print(r, flush=True)
            log.write(json.dumps(r) + "\n")
            log.flush()
        if step % a.save_every == 0:
            save(ema, a.ckpt, out / f"step{step}.pt")
    save(ema, a.ckpt, out / "last.pt")


# ------------------------------------------------------------------ evaluation on pasted sites (development only)


@torch.inference_mode()
def read(model, s, device):
    with _amp(device):
        return torch.sigmoid(model(torch.from_numpy(normalise(s))[None, None].to(device))[0].float())[0, 0].cpu().numpy()


def evaluate(a):
    """Same sites for every model. Threshold per model: finds --recall of the labelled ink on the untouched crops."""
    pieces = load_pieces(a.data, a.r44, a.scrolls, a.exclude, allow_held_out=True, windows=a.windows)
    base = load_reader(a.ckpt, a.device)
    rng = np.random.default_rng(a.seed)
    cases = []
    n = 0
    while len(cases) < a.sites_eval and n < 40 * a.sites_eval:
        n += 1
        p = pieces[n % len(pieces)]
        s, l = crop(rng, p, a.tile)
        at = find_site(rng, l, "blank", [])
        if at is None or not (l == 1).any():
            continue
        x = torch.from_numpy(normalise(s))[None, None].to(a.device)
        face = MID + teacher_read(base, x, a.device)[1][0].cpu().numpy()
        case = dict(piece=p, clean=s, label=l, at=at)
        y0, x0 = at
        seed = int(rng.integers(1 << 31))
        for name, kind, arm in (("void", "void_blank", "voids"), ("plug", "void_blank", "control"), ("ink", "ink_blank", "voids")):
            e = s.copy()
            r = paste(np.random.default_rng(seed), e, l, face, p, pieces, kind, arm, at)
            if r is None or r[2].sum() < 100:
                break
            case[name] = (e, r[2])
        else:
            cases.append(case)
    rows = {}
    for path in [a.ckpt, *a.models]:
        m = load_reader(path, a.device)
        R = [dict(clean=read(m, c["clean"], a.device), **{k: read(m, c[k][0], a.device) for k in ("void", "plug", "ink")}) for c in cases]
        ink = np.concatenate([r["clean"][c["label"] == 1] for r, c in zip(R, cases)])
        blank = np.concatenate([r["clean"][c["label"] == 0] for r, c in zip(R, cases)])
        t = np.quantile(ink, 1 - a.recall)
        y0x0 = [c["at"] for c in cases]
        frac = lambda k, fk: np.array([(r[k][y : y + S, x : x + S][c[fk][1]] >= t).mean() for r, c, (y, x) in zip(R, cases, y0x0)])
        void = frac("void", "void") - frac("plug", "plug")
        inkr = frac("ink", "ink") - frac("clean", "ink")
        order = np.argsort(np.r_[ink, blank], kind="stable")
        rank = np.empty(len(order))
        rank[order] = np.arange(1, len(order) + 1)
        auc = (rank[: len(ink)].sum() - len(ink) * (len(ink) + 1) / 2) / (len(ink) * len(blank))
        rows[path] = dict(t=t, void=void, ink=inkr, blank=(blank >= t).mean(), auc=auc)
    idx = np.random.default_rng(42).integers(0, len(cases), (10000, len(cases)))
    ci = lambda v: "[%+.3f, %+.3f]" % tuple(np.percentile(v[idx].mean(1), [2.5, 97.5]))
    b = rows[a.ckpt]
    print(f"{len(cases)} sites, recall {a.recall}. void = void minus plug; ink = pasted ink minus untouched")
    for k, r in rows.items():
        print(f"{Path(k).parent.name}/{Path(k).name}: t {r['t']:.3f}  void {r['void'].mean():+.3f} {ci(r['void'])}  "
              f"ink {r['ink'].mean():+.3f} {ci(r['ink'])}  blank {r['blank']:.4f}  auc {r['auc']:.4f}  | vs V5: "
              f"void {(r['void'] - b['void']).mean():+.3f} {ci(r['void'] - b['void'])}  ink {(r['ink'] - b['ink']).mean():+.3f} {ci(r['ink'] - b['ink'])}")


def mix(a):
    """Weight averages between the released model and a fine-tuned one (same ancestor, so they can be averaged)."""
    x, y = (torch.load(p, map_location="cpu", weights_only=True) for p in (a.ckpt, a.models[0]))
    for w in a.alpha:
        z = dict(x)
        z["state_dict"] = {k: torch.lerp(v.float(), y["state_dict"][k].float(), w).to(v.dtype) if v.is_floating_point() else v
                           for k, v in x["state_dict"].items()}
        torch.save(z, Path(a.models[0]).with_name(f"mix{w:.2f}.pt"))


if __name__ == "__main__":
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument("cmd", choices=["train", "eval", "mix"])
    P.add_argument("--data", type=Path)
    P.add_argument("--r44", type=Path)
    P.add_argument("--scrolls", nargs="*")
    P.add_argument("--exclude", nargs="*", default=["125754"], help="skip segments whose name contains this (r44 test sites)")
    P.add_argument("--windows", type=int, default=2, help="windows per segment, about 50 MB each")
    P.add_argument("--second", type=Path, help="second teacher with the Reader V3 / Argus V3 network, 17 layers")
    P.add_argument("--w-second", type=float, default=0.5, help="its share in the joint reading the student learns")
    P.add_argument("--ckpt", required=True)
    P.add_argument("--models", nargs="*", default=[])
    P.add_argument("--alpha", nargs="*", type=float, default=[0.25, 0.5, 0.75])
    P.add_argument("--out", default="runs/x")
    P.add_argument("--arm", choices=["voids", "control"], default="voids")
    P.add_argument("--device", default="cuda")
    P.add_argument("--seed", type=int, default=1)
    P.add_argument("--steps", type=int, default=1000)
    P.add_argument("--batch", type=int, default=4)
    P.add_argument("--tile", type=int, default=384)
    P.add_argument("--sites", type=int, default=3)
    P.add_argument("--p-edit", type=float, default=0.75)
    P.add_argument("--lr", type=float, default=2e-5)
    P.add_argument("--warmup", type=int, default=100)
    P.add_argument("--ema", type=float, default=0.995)
    P.add_argument("--focal", type=float, default=4.0)
    P.add_argument("--w-distil", type=float, default=1.0)
    P.add_argument("--w-guard", type=float, default=1.0)
    P.add_argument("--w-replay", type=float, default=0.25)
    P.add_argument("--w-paste", type=float, default=1.0)
    P.add_argument("--log-every", type=int, default=20)
    P.add_argument("--save-every", type=int, default=250)
    P.add_argument("--recall", type=float, default=0.8)
    P.add_argument("--sites-eval", type=int, default=40)
    a = P.parse_args()
    dict(train=train, eval=evaluate, mix=mix)[a.cmd](a)
