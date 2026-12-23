"""08、09 共用的函式：載入 run、整張推論、細絲幾何特徵、配對規則。"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
import torch
from pycocotools import mask as mu

import dgs_model as dm
import filament_baseline as fb


# ---- 載入 run
def load_run(run_dir, ckpt="best.pt", device=None):
    """依 run_dir/config.json 判斷是 baseline 還是 DGS，重建模型並載入權重"""
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    if "path" in cfg:                                   # 06_train_dgs.py 的 config 有 path 欄位
        model, _ = dm.load_spinelink(run_dir, ckpt, device)
        return model, cfg, "dgs"
    model = fb.load_model(os.path.join(run_dir, ckpt), cfg.get("encoder", "resnet34"), device)
    return model, cfg, "baseline"


def run_label(cfg):
    """表格裡用的模型名稱與 seed：('baseline' 或路徑名稱, seed, epochs)"""
    return (cfg.get("path", "baseline"), int(cfg.get("seed", 0)), int(cfg.get("epochs", 0)))


def best_setting(run_dir, ckpt="best.pt"):
    """讀 03／07 正式評估選出的設定（PQ 最高的 門檻、最小面積），分析時沿用，數字才和主表一致"""
    p = os.path.join(run_dir, "eval_" + os.path.splitext(ckpt)[0], "val_metrics.json")
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} 不存在：請先對這個 run 跑 03／07 正式評估")
    b = json.load(open(p))["best_by_pq"]
    return float(b["thr"]), int(b["min_area"])


def oracle_field(run_dir_cfg, dir_dir, o):
    """oracle 版本推論時需要的正確方向圖；其他版本回傳 None"""
    if not str(run_dir_cfg.get("path", "")).startswith("oracle"):
        return None
    return np.load(os.path.join(dir_dir, o + ".npy"))[0:2].astype(np.float32)


def predict_u8(model, kind, gray, device, tta=True, oracle_t=None):
    """整張影像推論，回傳 uint8 機率圖（0–255），格式與 03／07 存的 val_probs.npz 相同"""
    if kind == "dgs":
        p, _ = dm.predict_prob(model, gray, device, tta, oracle_t)
    else:
        p, _ = fb.predict_prob(model, gray, device, tta)
    return (p * 255).round().astype(np.uint8)


def load_saved_probs(run_dir, ckpt="best.pt"):
    """如果 07／03 用 --save_probs 存過機率圖，就直接讀（省掉重新推論）；沒有就回傳 None"""
    p = os.path.join(run_dir, "eval_" + os.path.splitext(ckpt)[0], "val_probs.npz")
    return np.load(p) if os.path.exists(p) else None


def label_instances(prob_u8, thr, min_area):
    """機率圖 -> 實例標號圖（int32，0=背景），規則與 fb.instances 完全相同（8 連通、去掉小塊）"""
    b = (prob_u8.astype(np.float32) / 255 > thr).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] < min_area
    small[0] = True
    lab[small[lab]] = 0
    return lab


# ---- 正確細絲與骨架
def filament_index(coco, order):
    """{標註者影像 id: [{'id', 'rle', 'spine'}, ...]}：每條正確細絲的遮罩（RLE）與骨架點 (N, 2)=(x, y)"""
    imgs = {str(im["id"]): im for im in coco["images"]}
    out = defaultdict(list)
    for a in coco["annotations"]:
        im = imgs[str(a["image_id"])]
        r = fb.seg_to_rle(a["segmentation"], im.get("height", fb.SIZE), im.get("width", fb.SIZE))
        sp = dm.spine_points(a["spine"], order) if a.get("spine") else None
        out[str(a["image_id"])].append(dict(id=a["id"], rle=r, spine=sp))
    return out


def clean_spine(p):
    """去掉連續重複的骨架點；少於 2 個點就回傳 None"""
    if p is None or len(p) < 2:
        return None
    keep = np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-6]
    p = p[keep]
    return p if len(p) >= 2 else None


def spine_features(p):
    """骨架的幾何特徵（原解析度像素）："""
    p = clean_spine(p)
    if p is None:
        return None
    seg = np.diff(p, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    length = float(L.sum())
    ang = np.degrees(np.arctan2(seg[:, 1], seg[:, 0])) % 180
    dev = np.minimum(np.minimum(ang, np.abs(ang - 90)), 180 - ang)
    c = p - p.mean(0)
    d = np.linalg.svd(c, full_matrices=False)[2][0]
    theta = math.degrees(math.atan2(d[1], d[0])) % 180
    return dict(length=length, theta=theta, axis_dev=float((dev * L).sum() / length),
                diag_frac=float(L[dev > 22.5].sum() / length),
                straightness=float(np.hypot(*(p[-1] - p[0])) / length))


def resample(p, step=1.0):
    """骨架每 step 像素取一點，回傳 (點 (M, 2), 每點從起點量起的弧長 (M,))"""
    p = clean_spine(p)
    L = np.hypot(*np.diff(p, axis=0).T)
    s = np.r_[0, np.cumsum(L)]
    t = np.linspace(0, s[-1], max(int(s[-1] / step) + 1, 2))
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1), t


def nearest_on_spine(xy, pts, s, chunk=4096):
    """每個像素 (x, y) 到骨架最近點的 (弧長位置, 距離)。分批計算避免記憶體爆掉"""
    out_s = np.empty(len(xy), np.float32)
    out_d = np.empty(len(xy), np.float32)
    for i in range(0, len(xy), chunk):
        q = xy[i:i + chunk, None, :].astype(np.float32)
        d2 = ((q - pts[None].astype(np.float32)) ** 2).sum(-1)
        j = d2.argmin(1)
        out_s[i:i + chunk] = s[j]
        out_d[i:i + chunk] = np.sqrt(d2[np.arange(len(j)), j])
    return out_s, out_d


# ---- 配對（與 error_breakdown 相同的規則）
def match_filaments(gt_rles, pred_text, iou_thr=fb.PQ_THR):
    """每條正確細絲的配對結果。回傳 (best_iou, status, n_touch) 三個長度=細絲數的陣列"""
    n = len(gt_rles)
    if not pred_text:
        return np.zeros(n), np.array(["missed"] * n, dtype=object), np.zeros(n, int)
    pred = fb._as_rle(pred_text)
    iou = np.asarray(mu.iou(gt_rles, pred, [0] * len(pred)), np.float64)
    inter = fb._inter(gt_rles, pred)
    parea = np.asarray(mu.area(pred), np.float64)[None, :]
    garea = np.asarray(mu.area(gt_rles), np.float64)[:, None]
    touch = (inter / parea > 0.3) | (inter / np.maximum(garea, 1) > 0.1)
    n_touch = touch.sum(1)
    hit = (iou > iou_thr).any(1)
    status = np.where(hit, "tp", np.where(n_touch >= 2, "split", np.where(n_touch == 1, "partial", "missed")))
    return iou.max(1), status.astype(object), n_touch


# ---- 其他
def stable_seed(*parts):
    """由文字產生固定的亂數種子（同一條細絲在每個模型、每次執行都得到同樣的隨機數）"""
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def read_run_tables(out_dir, suffix):
    """讀 out_dir 裡所有 <run>_<suffix>.csv 合併成一張表（不同機器跑的結果複製到同一個資料夾就能一起彙整）"""
    files = sorted(glob.glob(os.path.join(out_dir, f"*_{suffix}.csv")))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def md_table(df, floatfmt=".3f"):
    """DataFrame -> markdown 表格文字（不依賴 tabulate 套件）"""
    cols = list(df.columns)
    def f(v):
        return format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(f(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)
