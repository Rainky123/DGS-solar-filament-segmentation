"""方向頭與 DGS（Direction-Guided Scan）。U-Net、資料與評分沿用 filament_baseline.py。

    方向標籤  骨架折線 -> 1/4 解析度的 t=(cos2θ, sin2θ)
    方向頭    解碼器 1/4 特徵 F -> d=(u, v)，信心 c=min(|d|, 1)
    DGS       每個位置沿方向前後各走 K 步讀特徵，整理成 Δ，F' = F + c·WΔ
    loss      BCE+Dice + λd·骨架上的方向誤差 + λb·背景上的 |d|^2

座標：(x, y)，x 往右、y 往下，θ = atan2(dy, dx)。
path="oracle" 是早期版本，信心直接取自正確方向圖，等於洩漏了細絲位置，
報告中改用 oracle_dir。
"""
from __future__ import annotations

import json
import math
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pycocotools import mask as mu

import filament_baseline as fb

GRID = 4                  # 方向圖與 DGS 在 1/4 解析度上運作
G = fb.SIZE // GRID       # 2048 / 4 = 512
PATHS = ("ours", "learned", "gradient", "fixed", "oracle", "oracle_dir")
POOLS = ("mean", "attn")   # DGS 怎麼把路徑上的 2K+1 個取樣彙整成一個摘要


# ---- 1. 方向標籤
def spine_points(spine, order="xy"):
    """骨架是扁平的數字串 [a1, b1, a2, b2, ...]，轉成 (N, 2) 的 (x, y) 座標（原解析度像素）"""
    p = np.asarray(spine, np.float32).reshape(-1, 2)
    return p if order == "xy" else p[:, ::-1].copy()


def detect_spine_order(coco, n=300, seed=0):
    """自動判斷骨架座標順序：骨架點應該落在同一條細絲的多邊形裡面"""
    rng = np.random.default_rng(seed)
    anns = [a for a in coco["annotations"] if a.get("spine")]
    pick = rng.choice(len(anns), min(n, len(anns)), replace=False)
    score = {"xy": [], "yx": []}
    for i in pick:
        a = anns[i]
        m = mu.decode(fb.seg_to_rle(a["segmentation"])).astype(bool)
        for order in score:
            p = np.round(spine_points(a["spine"], order)).astype(int)
            ok = (p[:, 0] >= 0) & (p[:, 0] < fb.SIZE) & (p[:, 1] >= 0) & (p[:, 1] < fb.SIZE)
            inside = np.zeros(len(p), bool)
            inside[ok] = m[p[ok, 1], p[ok, 0]]          # 遮罩索引是 [y, x]
            score[order].append(inside.mean())
    stats = {k: float(np.mean(v)) for k, v in score.items()}
    return max(stats, key=stats.get), stats


def direction_map(spines_by_annotator, order="xy", width=3):
    """把一張影像所有標註者的骨架畫成方向圖（1/4 解析度，G×G）"""
    tsum = np.zeros((2, G, G), np.float32)
    cnt = np.zeros((G, G), np.float32)
    for spines in spines_by_annotator:                    # 一位標註者的所有骨架
        u = np.zeros((G, G), np.float32)
        v = np.zeros((G, G), np.float32)
        m = np.zeros((G, G), np.uint8)
        for sp in spines:
            p = spine_points(sp, order) / GRID            # 換算到 1/4 解析度
            for a, b in zip(p[:-1], p[1:]):
                d = b - a
                if d[0] ** 2 + d[1] ** 2 < 1e-6:          # 重複的點，跳過
                    continue
                th = math.atan2(float(d[1]), float(d[0]))
                pa = (int(round(a[0])), int(round(a[1])))
                pb = (int(round(b[0])), int(round(b[1])))
                cv2.line(u, pa, pb, math.cos(2 * th), width)
                cv2.line(v, pa, pb, math.sin(2 * th), width)
                cv2.line(m, pa, pb, 1, width)
        tsum[0] += u
        tsum[1] += v
        cnt += m
    t = tsum / np.maximum(cnt, 1)[None]
    return t, cnt > 0


def background_mask(union_full, disk_meta, margin=4):
    """「遠離細絲的背景」Ω_B（1/4 解析度）：日面內、而且離任何細絲超過 margin 格（原圖 4×margin 像素）"""
    small = cv2.resize(union_full.astype(np.uint8), (G, G), interpolation=cv2.INTER_AREA) > 0
    near = cv2.dilate(small.astype(np.uint8), np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)) > 0
    cx, cy, r = disk_meta[0] / GRID, disk_meta[1] / GRID, disk_meta[2] / GRID
    yy, xx = np.ogrid[:G, :G]
    disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= (r - 2) ** 2
    return disk & ~near


def spines_index(coco):
    """{標註者影像 id: [骨架, 骨架, ...]}（沒有骨架的細絲略過）"""
    out = {}
    for a in coco["annotations"]:
        if a.get("spine"):
            out.setdefault(str(a["image_id"]), []).append(a["spine"])
    return out


def build_direction_cache(coco, obs, ids, cache_dir, dir_dir, order, log=print):
    """為每張影像存一個 float16 的 .npy（4, G, G）：[u, v, 骨架遮罩, 背景遮罩]"""
    os.makedirs(dir_dir, exist_ok=True)
    meta = json.load(open(os.path.join(cache_dir, "meta.json")))
    sp = spines_index(coco)
    t0, todo = time.time(), [o for o in ids if not os.path.exists(os.path.join(dir_dir, o + ".npy"))]
    for k, o in enumerate(todo):
        per_ann = [sp.get(a, []) for a in obs[o]["annotators"]]
        t, smask = direction_map(per_ann, order)
        u = obs[o]["union"]
        union = mu.decode(u) if u is not None else np.zeros((fb.SIZE, fb.SIZE), np.uint8)
        bg = background_mask(union, meta[o]["meta"])
        np.save(os.path.join(dir_dir, o + ".npy"),
                np.concatenate([t, smask[None], bg[None]]).astype(np.float16))
        if (k + 1) % 100 == 0:
            log(f"direction maps {k + 1}/{len(todo)} ({time.time() - t0:.0f}s)")
    log(f"direction cache ready: {len(ids)} images in {dir_dir} ({time.time() - t0:.0f}s for {len(todo)} new)")


# ---- 2. 訓練資料（裁切+方向標籤）
def augment_direction(d, k, flip):
    """資料增強時，方向標籤要和影像一起轉："""
    d = np.rot90(d, k, (1, 2)).copy()
    if k % 2:
        d[0:2] *= -1
    if flip:
        d = d[:, :, ::-1].copy()
        d[1] *= -1
    return d


class DirCropDataset(fb.CropDataset):
    """和 baseline 的 CropDataset 相同（同樣的裁切、同樣的增強），另外回傳該裁切的方向標籤（1/4 解析度）"""

    def __init__(self, obs, ids, dir_dir, **kw):
        super().__init__(obs, ids, **kw)
        assert self.cache_dir, "DirCropDataset needs cache_dir (run 01_prepare_data.py first)"
        self.dir_dir = dir_dir

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i, int(time.time() * 1e6) % 2**31))
        o = self.ids[i // self.per_image]
        c = self.crop
        m = self.meta[o]
        arr = np.load(os.path.join(self.cache_dir, o + ".npy"), mmap_mode="r")
        y0, x0 = self._window(rng, m["pos"])
        y0, x0 = y0 - y0 % GRID, x0 - x0 % GRID                      # 對齊 1/4 網格
        win = np.asarray(arr[:, y0:y0 + c, x0:x0 + c])
        x, _ = fb.make_channels(win[0], win[1], m["meta"], x0, y0)
        y = win[2].astype(np.float32)
        dmap = np.load(os.path.join(self.dir_dir, o + ".npy"), mmap_mode="r")
        d = np.asarray(dmap[:, y0 // GRID:(y0 + c) // GRID, x0 // GRID:(x0 + c) // GRID]).astype(np.float32)
        if self.augment:
            k, flip = int(rng.integers(4)), bool(rng.random() < 0.5)
            x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k)
            if flip:
                x, y = x[:, :, ::-1], y[:, ::-1]
            d = augment_direction(d, k, flip)
        return (torch.from_numpy(x.copy()), torch.from_numpy(y.copy())[None], torch.from_numpy(d))


# ---- 3. 方向與描線
def tangent_and_confidence(d, eps=1e-12):
    """由倍角向量 d=(u, v) 算出單位切線 e 與信心值 c=min(|d|, 1)"""
    r = torch.sqrt(d[..., 0:1] ** 2 + d[..., 1:2] ** 2 + eps)
    c2, s2 = d[..., 0:1] / r, d[..., 1:2] / r                         # cos2θ, sin2θ
    v = torch.where(c2 > 0, torch.cat([1 + c2, s2], -1), torch.cat([s2, 1 - c2], -1))
    e = F.normalize(v, dim=-1, eps=1e-12)
    c = r.clamp(0, 1)
    return e, c


def sample(field, pos, padding="zeros"):
    """雙線性取樣：在非整數位置 pos 讀出 field 的值（用周圍四格按距離加權）"""
    H, W = field.shape[-2:]
    shape = pos.shape[1:-1]
    g = pos.reshape(pos.shape[0], -1, 1, 2)
    g = torch.stack([g[..., 0] / (W - 1) * 2 - 1, g[..., 1] / (H - 1) * 2 - 1], -1)   # 換成 [-1, 1]
    # 一律用 float32 取樣：座標最大到 511，用半精度表示時誤差接近半格
    out = F.grid_sample(field.float(), g.float(), mode="bilinear", padding_mode=padding, align_corners=True)
    return out.reshape(field.shape[0], field.shape[1], *shape)


def trace_paths(dfield, K, h):
    """從每個位置出發，沿方向場往前走 K 步、往後走 K 步"""
    B, _, H, W = dfield.shape
    yy, xx = torch.meshgrid(torch.arange(H, device=dfield.device, dtype=dfield.dtype),
                            torch.arange(W, device=dfield.device, dtype=dfield.dtype), indexing="ij")
    x0 = torch.stack([xx, yy], -1)[None].expand(B, H, W, 2)
    e0, _ = tangent_and_confidence(dfield.permute(0, 2, 3, 1))       # 出發點的方向 e(x_0)
    sides = []
    for sgn in (1.0, -1.0):                                            # 往前（+e）與往後（−e）
        x, s, seq = x0, sgn * e0, []
        for _ in range(K):
            x = x + h * s
            d = sample(dfield, x, padding="border").permute(0, 2, 3, 1)
            e, c = tangent_and_confidence(d)
            sigma = torch.where((e * s).sum(-1, keepdim=True) >= 0, 1.0, -1.0)
            s = F.normalize(c * sigma * e + (1 - c) * s, dim=-1, eps=1e-6)
            seq.append(x)
        sides.append(seq)
    fwd, bwd = sides
    return torch.stack(bwd[::-1] + [x0] + fwd, 1)


def straight_paths(B, H, W, K, h, device, dtype):
    """Fixed 版本：每個位置固定走一條水平線、一條垂直線（各 2K+1 個點）"""
    yy, xx = torch.meshgrid(torch.arange(H, device=device, dtype=dtype),
                            torch.arange(W, device=device, dtype=dtype), indexing="ij")
    x0 = torch.stack([xx, yy], -1)[None].expand(B, H, W, 2)
    steps = torch.arange(-K, K + 1, device=device, dtype=dtype) * h
    out = []
    for dvec in ((1.0, 0.0), (0.0, 1.0)):
        dv = torch.tensor(dvec, device=device, dtype=dtype)
        out.append(x0[:, None] + steps[None, :, None, None, None] * dv)
    return out


def structure_tensor_field(img, win=5, eps=1e-6):
    """Gradient 版本的方向場：由影像本身算（不需學習、不用標註）"""
    x = F.avg_pool2d(img, GRID)
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=x.dtype, device=x.device)[None, None] / 8
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, kx.transpose(-1, -2), padding=1)
    box = lambda z: F.avg_pool2d(z, win, 1, win // 2)
    jxx, jyy, jxy = box(gx * gx), box(gy * gy), box(gx * gy)
    tr = jxx + jyy + eps
    return torch.cat([-(jxx - jyy) / tr, -2 * jxy / tr], 1)


class DGS(nn.Module):
    """方向引導描線模組"""

    def __init__(self, ch, mid=32, K=16, h=1.0, path="ours", pool="mean"):
        super().__init__()
        assert path in PATHS, path
        assert pool in POOLS, pool
        self.K, self.h, self.path, self.pool = K, h, path, pool
        self.reduce = nn.Conv2d(ch, mid, 1)
        self.step_emb = nn.Parameter(torch.zeros(1, mid, 2 * K + 1))
        nn.init.normal_(self.step_emb, std=0.02)
        self.seq = nn.Sequential(nn.Conv1d(mid, mid, 3, padding=1), nn.GELU(),
                                 nn.Conv1d(mid, mid, 3, padding=1))
        self.W = nn.Conv2d(mid, ch, 1)
        nn.init.zeros_(self.W.weight)
        nn.init.zeros_(self.W.bias)
        if pool == "attn":                                               # 每一步一個分數；初始為 0 -> 等同平均
            self.score = nn.Conv1d(mid, 1, 1)
            nn.init.zeros_(self.score.weight)
            nn.init.zeros_(self.score.bias)
        self.last_weights = None                                         # attn 版本最近一次的權重（分析用）

    def paths(self, dfield, B, H, W, device, dtype):
        if self.path == "fixed":
            return straight_paths(B, H, W, self.K, self.h, device, dtype)
        if self.path == "learned":                                    # 路徑可回傳梯度
            return [trace_paths(dfield.float(), self.K, self.h)]
        with torch.no_grad():                                           # 路徑不回傳梯度
            return [trace_paths(dfield.detach().float(), self.K, self.h)]

    def forward(self, Fm, dfield, c0):
        B, _, H, W = Fm.shape
        g = self.reduce(Fm)
        deltas = []
        for P in self.paths(dfield, B, H, W, Fm.device, torch.float32):   # P: (B, T, H, W, 2)
            T = P.shape[1]
            S = sample(g, P.permute(0, 2, 3, 1, 4))                     # (B, mid, H, W, T)
            S = S + self.step_emb[:, :, None, None, :].to(S.dtype)
            seq = S.permute(0, 2, 3, 1, 4).reshape(B * H * W, -1, T)   # 每個位置一條長度 T 的序列
            seq = seq + self.seq(seq)
            if self.pool == "attn":
                w = torch.softmax(self.score(seq).float(), dim=-1).to(seq.dtype)   # (B*H*W, 1, T)
                self.last_weights = w.detach().reshape(B, H, W, T)
                summ = (seq * w).sum(-1)
            else:
                summ = seq.mean(-1)
            deltas.append(summ.reshape(B, H, W, -1).permute(0, 3, 1, 2))
        delta = torch.stack(deltas).mean(0)                              # Fixed 有兩條路徑，取平均
        return Fm + c0 * self.W(delta)


class SpineLinkNet(nn.Module):
    """baseline U-Net + 方向頭 + DGS"""

    def __init__(self, encoder="resnet34", pretrained=True, path="ours", K=16, h=1.0, mid=32, pool="mean"):
        super().__init__()
        self.path = path
        self.unet = fb.build_model(encoder, pretrained)
        self.block, ch = self._find_quarter_block()
        self.dir_head = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True),
                                      nn.Conv2d(ch, 2, 1))
        self.dgs = DGS(ch, mid, K, h, path, pool)
        self.oracle = None          # oracle 版本：正確方向場 (B, 2, H/4, W/4)
        self._grad_field = None     # gradient 版本：由輸入影像算出的方向場
        self.last_dir = None
        self.unet.decoder.blocks[self.block].register_forward_hook(self._inject)

    def _find_quarter_block(self):
        """用一張假影像試跑，找出輸出解析度剛好是 1/4 的解碼器區塊與它的通道數"""
        shapes = []
        hooks = [b.register_forward_hook(lambda m, i, o: shapes.append(o.shape))
                 for b in self.unet.decoder.blocks]
        with torch.no_grad():
            self.unet.eval()
            self.unet(torch.zeros(1, 3, 64, 64))
        for hk in hooks:
            hk.remove()
        for i, s in enumerate(shapes):
            if s[-1] == 64 // GRID:
                return i, s[1]
        raise RuntimeError(f"no decoder block at 1/{GRID} resolution: {shapes}")

    def _inject(self, module, inputs, Fm):
        d = self.dir_head(Fm)
        self.last_dir = d
        if self.path in ("ours", "learned"):
            dfield = d
        elif self.path == "oracle":
            dfield = self.oracle.to(Fm.device, Fm.dtype)
        elif self.path == "oracle_dir":
            t = self.oracle.to(Fm.device).float()
            mag = torch.sqrt((t ** 2).sum(1, keepdim=True) + 1e-12)
            cp = torch.sqrt((d.float() ** 2).sum(1, keepdim=True) + 1e-12).clamp(max=1)   # 預測的信心
            dfield = torch.where(mag > 0.05, cp * t / mag, d.float()).to(Fm.dtype)        # 骨架上換成正確方向
        elif self.path == "gradient":
            dfield = self._grad_field.to(Fm.dtype)
        else:                                                            # fixed
            dfield = None
        if dfield is None:
            c0 = torch.ones_like(Fm[:, :1])
        else:
            c0 = torch.sqrt((dfield.float() ** 2).sum(1, keepdim=True) + 1e-12).clamp(max=1).to(Fm.dtype)
        return self.dgs(Fm, dfield, c0)

    def forward(self, x):
        if self.path == "gradient":
            with torch.no_grad():
                self._grad_field = structure_tensor_field(x[:, 1:2].float())   # 第 2 通道是 CLAHE 影像
        return self.unet(x)


# ---- 4. loss
def spinelink_loss(logits, y, dpred, dtgt, lam_d=1.0, lam_b=0.1):
    """L = L_BCE+Dice + λ_d·mean_{骨架}|d̂ − t|₁ + λ_b·mean_{背景}|d̂|²"""
    seg = fb.dice_bce(logits, y)
    dpred = dpred.float()
    t, sp, bg = dtgt[:, 0:2], dtgt[:, 2:3] > 0.5, dtgt[:, 3:4] > 0.5
    zero = dpred.sum() * 0
    ld = (dpred - t).abs().sum(1, keepdim=True)[sp].mean() if sp.any() else zero
    lb = (dpred ** 2).sum(1, keepdim=True)[bg].mean() if bg.any() else zero
    return seg + lam_d * ld + lam_b * lb, dict(seg=seg.item(), dir=float(ld.detach()), bg=float(lb.detach()))


def orientation_error_deg(dpred, dtgt):
    """骨架像素上，預測方向與正確方向的平均角度差（0–90 度）"""
    sp = dtgt[:, 2] > 0.5
    if not sp.any():
        return float("nan")
    a = 0.5 * torch.atan2(dpred[:, 1].float(), dpred[:, 0].float())
    b = 0.5 * torch.atan2(dtgt[:, 1], dtgt[:, 0])
    diff = torch.remainder(a - b + math.pi / 2, math.pi) - math.pi / 2
    return float(diff.abs()[sp].mean() * 180 / math.pi)


# ---- 5. 整張影像推論
def _flip_dir(t, axis):
    """翻轉方向場：空間翻轉，且 sin2θ（第 2 通道）變號。axis=-1 左右、-2 上下"""
    t = t.flip(axis).clone()
    t[:, 1] *= -1
    return t


@torch.no_grad()
def predict_prob(model, g, device, tta=True, oracle_t=None):
    """整張 2048×2048 推論 -> 機率圖與日面遮罩（和 baseline 的 predict_prob 相同，多支援 oracle）"""
    model.eval()
    x, inside = fb.prepare(g)
    t = torch.from_numpy(x)[None].to(device)
    ot = torch.from_numpy(np.asarray(oracle_t, np.float32))[None].to(device) if oracle_t is not None else None
    amp = device.type == "cuda"

    def run(xx, o):
        model.oracle = o
        with torch.autocast(device.type, enabled=amp):
            return torch.sigmoid(model(xx).float())

    p = run(t, ot)
    if tta:
        p = p + run(t.flip(-1), _flip_dir(ot, -1) if ot is not None else None).flip(-1)
        p = p + run(t.flip(-2), _flip_dir(ot, -2) if ot is not None else None).flip(-2)
        p = p / 3
    return p[0, 0].float().cpu().numpy() * inside, inside


def cache_probs(model, obs, ids, device, tta=True, dir_dir=None):
    """{觀測: uint8 機率圖}，之後換門檻／最小面積不必重跑模型（同 baseline）"""
    out = {}
    for o in ids:
        ot = None
        if model.path.startswith("oracle"):
            ot = np.load(os.path.join(dir_dir, o + ".npy"))[0:2].astype(np.float32)
        p, _ = predict_prob(model, fb.read_gray(obs[o]["path"]), device, tta, ot)
        out[o] = (p * 255).round().astype(np.uint8)
    return out


# ---- 6. 訓練迴圈
def train_spinelink(obs, train_ids, val_ids, out_dir, cache_dir, dir_dir, path="ours", encoder="resnet34",
                    pretrained=True, K=16, h=1.0, mid=32, lam_d=1.0, lam_b=0.1, epochs=30, crop=512,
                    per_image=4, batch_size=8, lr=3e-4, workers=4, seed=0, eval_every=5, eval_limit=40,
                    thr=0.5, min_area=100, log=print, device=None, resume=False, init=None, freeze=(), pool="mean"):
    """訓練 SpineLinkNet。流程、學習率排程、存檔方式都和 baseline 的 fb.train 相同，另外："""
    os.makedirs(out_dir, exist_ok=True)
    fb.set_seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if path == "learned":
        lam_d, lam_b = 0.0, 0.0
    model = SpineLinkNet(encoder, pretrained and init is None, path, K, h, mid, pool).to(device)
    if init:
        sd = torch.load(init, map_location=device)
        sd = sd["model"] if isinstance(sd, dict) and "opt" in sd else sd
        model.unet.load_state_dict(sd)
        log(f"U-Net initialised from {init}")
    if freeze:
        n_tr, n_all = fb.freeze_backbone(model.unet, tuple(freeze))
        log(f"frozen {freeze}: trainable {n_tr:,} / {n_all:,} parameters")
    ds = DirCropDataset(obs, train_ids, dir_dir, crop=crop, per_image=per_image, seed=seed, cache_dir=cache_dir)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=workers,
                                     drop_last=len(ds) >= batch_size, pin_memory=device.type == "cuda",
                                     persistent_workers=workers > 0)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    total = epochs * max(len(dl), 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s / total, 1))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    hist, best, start = [], -1.0, 1
    ckpt = os.path.join(out_dir, "checkpoint.pt")
    if resume and os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if ck.get("scaler") and scaler.is_enabled():      # CPU 上存的 checkpoint 沒有 scaler 狀態
            scaler.load_state_dict(ck["scaler"])
        hist, best, start = ck["hist"], ck["best"], ck["epoch"] + 1
        log(f"resumed from {ckpt}: epoch {ck['epoch']} done, best val PQ {best:.4f}")
    log(f"path={path} K={K} h={h} lam_d={lam_d} lam_b={lam_b} | device={device} | "
        f"train obs={len(train_ids)} val obs={len(val_ids)} | {len(dl)} steps/epoch x {epochs} epochs")
    for ep in range(start, epochs + 1):
        model.train()
        if freeze:
            fb.keep_frozen_bn_eval(model.unet, tuple(freeze))
        t0 = time.time()
        tot = dl_ = bl_ = oe = 0.0
        n = no = 0
        di = dsum = 0.0
        for x, y, d in dl:
            x, y, d = x.to(device, non_blocking=True), y.to(device, non_blocking=True), d.to(device, non_blocking=True)
            if path.startswith("oracle"):
                model.oracle = d[:, 0:2]
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(x).float()
            loss, parts = spinelink_loss(logits, y, model.last_dir, d, lam_d, lam_b)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(x); dl_ += parts["dir"] * len(x); bl_ += parts["bg"] * len(x); n += len(x)
            with torch.no_grad():
                e = orientation_error_deg(model.last_dir.detach(), d)
                if e == e:                                  # 不是 NaN
                    oe += e; no += 1
                pb = (logits.detach() > 0).float()
                di += float((pb * y).sum()); dsum += float(pb.sum() + y.sum())
        rec = dict(epoch=ep, loss=tot / max(n, 1), dir_loss=dl_ / max(n, 1), bg_loss=bl_ / max(n, 1),
                   orient_err=oe / max(no, 1), train_dice=2 * di / dsum if dsum else 1.0,
                   sec=round(time.time() - t0, 1))
        if ep % eval_every == 0 or ep == epochs:
            ids = val_ids[:eval_limit] if eval_limit else val_ids
            t1 = time.time()
            probs = cache_probs(model, obs, ids, device, tta=False, dir_dir=dir_dir)
            rec.update({f"val_{k}": v for k, v in fb.evaluate_probs(probs, obs, thr, min_area).items()})
            rec["eval_sec"] = round(time.time() - t1, 1)
            if rec["val_pq"] > best:
                best = rec["val_pq"]
                torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))
                rec["saved_best"] = True
        hist.append(rec)
        log(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
        torch.save(model.state_dict(), os.path.join(out_dir, "last.pt"))
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), hist=hist, best=best, epoch=ep), ckpt)
        json.dump(hist, open(os.path.join(out_dir, "history.json"), "w"), indent=1)
    return model, hist


def load_spinelink(run_dir, ckpt="best.pt", device=None):
    """依 run_dir/config.json 重建模型並載入權重（評估、提交時用）"""
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SpineLinkNet(cfg["encoder"], False, cfg["path"], cfg["K"], cfg["h"], cfg["mid"],
                         cfg.get("pool", "mean")).to(device)                # 舊 run 沒有 pool 欄位=mean
    model.load_state_dict(torch.load(os.path.join(run_dir, ckpt), map_location=device))
    return model, cfg
