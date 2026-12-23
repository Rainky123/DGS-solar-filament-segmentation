"""Baseline 共用模組：資料讀取、前處理、U-Net、PQ / Dice 評分、訓練迴圈。

流程：影像 -> U-Net -> 機率圖 -> 門檻 -> 連通區塊 -> 去掉小區塊 -> 每塊算一條細絲

資料（Kaggle filament-segmentation-2026 / MAGFiLO 1.0）解壓後會自動往下找標註 json 與影像。
COCO 的 image id 是 "<標註者>-<觀測>"，同一張影像可能有 1-3 位標註者。
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import math
import os
import random
import time
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pycocotools import mask as mu   # COCO 的遮罩工具：RLE 編碼／解碼、IoU、面積

SIZE = 2048      # 所有影像都是 2048×2048
PQ_THR = 0.5     # PQ 的配對門檻：IoU > 0.5 才算命中


# ---- data
def find_data(root):
    """在 root 底下自動找到 (訓練標註 json, 訓練影像資料夾, 測試影像資料夾或 None)"""
    js = sorted(glob.glob(os.path.join(root, "**", "*train*.json"), recursive=True))
    if not js:
        raise FileNotFoundError(f"no *train*.json under {root}")
    train_json = js[0]
    tdir = os.path.dirname(train_json)
    # 優先找和 json 同一層的 train_images，找不到再全域搜尋
    cands = [os.path.join(tdir, "train_images")] + sorted(
        glob.glob(os.path.join(root, "**", "train_images"), recursive=True))
    train_dir = next((c for c in cands if os.path.isdir(c)), tdir)
    test = sorted(glob.glob(os.path.join(root, "**", "test_images"), recursive=True))
    return train_json, train_dir, (test[0] if test else None)


def obs_of(image_id):
    """'<標註者>-<觀測>' -> '<觀測>'（取出實體影像的名稱）"""
    s = str(image_id)
    return s.split("-", 1)[1] if "-" in s else s


def seg_to_rle(seg, h=SIZE, w=SIZE):
    """把 COCO 的 segmentation（多邊形 list 或 RLE）轉成一個壓縮 RLE"""
    if isinstance(seg, dict):
        if isinstance(seg["counts"], list):          # 未壓縮的 RLE
            return mu.frPyObjects(seg, h, w)
        c = seg["counts"]                             # 已壓縮的 RLE
        return {"size": seg["size"], "counts": c.encode("ascii") if isinstance(c, str) else c}
    polys = [p for p in seg if len(p) >= 6]           # 多邊形（MAGFiLO 用這種），至少 3 個點
    if not polys:
        return mu.encode(np.zeros((h, w), np.uint8, order="F"))
    rles = mu.frPyObjects(polys, h, w)
    return mu.merge(rles) if len(rles) > 1 else rles[0]   # 一條細絲若有多個多邊形就合併


def rle_text(r):
    """RLE 的 counts 轉成文字（提交檔與評分程式用文字格式）"""
    c = r["counts"]
    return c.decode("ascii") if isinstance(c, bytes) else str(c)


def load_index(train_json, train_dir):
    """讀標註，整理成以「觀測（實體影像）」為單位的字典"""
    coco = json.load(open(train_json))
    imgs = {str(im["id"]): im for im in coco["images"]}
    per_img = defaultdict(list)                       # 標註者影像 id -> 這位標註者畫的細絲
    for a in coco["annotations"]:
        im = imgs[str(a["image_id"])]
        per_img[str(a["image_id"])].append(
            seg_to_rle(a["segmentation"], im.get("height", SIZE), im.get("width", SIZE)))
    obs = {}
    for iid, im in sorted(imgs.items()):
        o = obs_of(iid)
        d = obs.setdefault(o, {"path": os.path.join(train_dir, os.path.basename(im["file_name"])),
                               "annotators": {}})
        d["annotators"][iid] = per_img.get(iid, [])
    for d in obs.values():
        allr = [r for rl in d["annotators"].values() for r in rl]
        d["union"] = mu.merge(allr) if allr else None
    return coco, dict(sorted(obs.items()))


def describe(coco, obs):
    """印出資料統計與標註欄位（例如確認有沒有 spine 骨架欄位）"""
    print(f"annotator-images: {len(coco['images'])} | annotations: {len(coco['annotations'])} "
          f"| observations: {len(obs)}")
    print("annotators per observation:", dict(Counter(len(d['annotators']) for d in obs.values())))
    n = np.array([len(r) for d in obs.values() for r in d["annotators"].values()])
    print(f"filaments per annotator-image: mean {n.mean():.2f}, median {np.median(n):.0f}, max {n.max()}")
    print("image keys:", sorted(coco["images"][0].keys()))
    keys = Counter(k for a in coco["annotations"] for k in a.keys())
    print("annotation keys (count):", dict(keys))
    # 印出非標準 COCO 欄位的範例（例如 spine）
    extra = [k for k in keys if k not in ("id", "image_id", "category_id", "segmentation",
                                          "area", "bbox", "iscrowd")]
    a0 = coco["annotations"][0]
    for k in extra:
        v = a0[k]
        s = json.dumps(v)[:200]
        print(f"  example {k}: {s}")
    missing = [d["path"] for d in obs.values() if not os.path.exists(d["path"])]
    print(f"missing image files: {len(missing)}" + (f" e.g. {missing[0]}" if missing else ""))


def fold_of(o, n_folds=3):
    """用觀測名稱的 md5 雜湊決定 fold：結果固定、可重現，"""
    return int(hashlib.md5(o.encode()).hexdigest(), 16) % n_folds


def split(obs, fold=0, n_folds=3):
    """回傳 (訓練觀測清單, 驗證觀測清單)：第 fold 份當驗證，其餘當訓練"""
    tr = [o for o in obs if fold_of(o, n_folds) != fold]
    va = [o for o in obs if fold_of(o, n_folds) == fold]
    return tr, va


# ---- input
# 影像 -> 模型輸入（3 個通道）
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16))   # 局部對比增強，讓淡的細絲更明顯


def read_gray(path):
    """讀成灰階 2048×2048（尺寸不同就縮放）"""
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    if g.shape != (SIZE, SIZE):
        g = cv2.resize(g, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return g


def find_disk(g):
    """找太陽日面：亮度 > 30 的最大區塊，取最小外接圓 -> (圓心 x, 圓心 y, 半徑)"""
    m = (g > 30).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return SIZE / 2, SIZE / 2, SIZE / 2
    (cx, cy), r = cv2.minEnclosingCircle(max(cnts, key=cv2.contourArea))
    return float(cx), float(cy), float(r)


def image_meta(g):
    """日面位置與日面內亮度的平均、標準差：(cx, cy, r, mean, std)"""
    cx, cy, r = find_disk(g)
    yy, xx = np.ogrid[:g.shape[0], :g.shape[1]]
    v = g[(xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2].astype(np.float32)
    mu_, sd = (float(v.mean()), float(v.std()) + 1e-6) if v.size else (0.0, 1.0)
    return cx, cy, r, mu_, sd


def make_channels(gray, clahe, meta, x0=0, y0=0):
    """組成模型輸入 float32 (3, h, w)，(x0, y0) 是這塊視窗在整張圖的左上角："""
    cx, cy, r, mu_, sd = meta
    h, w = gray.shape
    yy, xx = np.ogrid[y0:y0 + h, x0:x0 + w]
    inside = ((xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2)
    a = (gray.astype(np.float32) - mu_) / sd * inside
    b = clahe.astype(np.float32) / 127.5 - 1
    c = inside.astype(np.float32) - 0.5
    return np.stack([a, b, c]).astype(np.float32), inside


def prepare(g):
    """整張影像的模型輸入 (3, 2048, 2048) 與日面遮罩"""
    return make_channels(g, _clahe.apply(g), image_meta(g))


def build_cache(obs, ids, cache_dir, log=print):
    """把每張影像只解碼一次，存成 uint8 的 .npy：[灰階, CLAHE, 標註聯集遮罩]（每張約 12.6 MB）"""
    os.makedirs(cache_dir, exist_ok=True)
    mpath = os.path.join(cache_dir, "meta.json")
    meta = json.load(open(mpath)) if os.path.exists(mpath) else {}
    t0, todo = time.time(), [o for o in ids if o not in meta or
                             not os.path.exists(os.path.join(cache_dir, o + ".npy"))]
    rng = np.random.default_rng(0)
    for k, o in enumerate(todo):
        g = read_gray(obs[o]["path"])
        u = obs[o]["union"]
        y = mu.decode(u) if u is not None else np.zeros((SIZE, SIZE), np.uint8)
        np.save(os.path.join(cache_dir, o + ".npy"), np.stack([g, _clahe.apply(g), y]).astype(np.uint8))
        ys, xs = np.nonzero(y)
        sel = rng.choice(len(ys), min(len(ys), 1000), replace=False) if len(ys) else []
        meta[o] = dict(meta=list(image_meta(g)), pos=[[int(ys[j]), int(xs[j])] for j in sel])
        if (k + 1) % 100 == 0:                         # 每 100 張存一次，中斷也不會全部重來
            log(f"cached {k + 1}/{len(todo)} ({time.time() - t0:.0f}s)")
            json.dump(meta, open(mpath, "w"))
    json.dump(meta, open(mpath, "w"))
    log(f"cache ready: {len(ids)} images in {cache_dir} ({time.time() - t0:.0f}s for {len(todo)} new)")
    return meta


class CropDataset(torch.utils.data.Dataset):
    """訓練資料集：從原解析度影像隨機裁出 crop×crop 的小塊，約一半的裁切以細絲像素為中心"""

    def __init__(self, obs, ids, crop=512, per_image=4, pos_frac=0.5, augment=True, seed=0,
                 cache_dir=None):
        self.obs, self.ids, self.crop = obs, list(ids), crop
        self.per_image, self.pos_frac, self.augment = per_image, pos_frac, augment
        self.seed, self.cache_dir = seed, cache_dir
        self.meta = json.load(open(os.path.join(cache_dir, "meta.json"))) if cache_dir else None

    def __len__(self):
        return len(self.ids) * self.per_image

    def _window(self, rng, pos):
        """決定裁切左上角：機率 pos_frac 以某個細絲像素為中心（加一點隨機位移），否則完全隨機"""
        c = self.crop
        if rng.random() < self.pos_frac and len(pos):
            yc, xc = pos[int(rng.integers(len(pos)))]
            y0 = int(np.clip(yc - c // 2 + rng.integers(-c // 4, c // 4 + 1), 0, SIZE - c))
            x0 = int(np.clip(xc - c // 2 + rng.integers(-c // 4, c // 4 + 1), 0, SIZE - c))
        else:
            y0, x0 = int(rng.integers(0, SIZE - c + 1)), int(rng.integers(0, SIZE - c + 1))
        return y0, x0

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i, int(time.time() * 1e6) % 2**31))
        o = self.ids[i // self.per_image]
        c = self.crop
        if self.cache_dir:
            m = self.meta[o]
            arr = np.load(os.path.join(self.cache_dir, o + ".npy"), mmap_mode="r")   # 只映射、不整個讀進記憶體
            y0, x0 = self._window(rng, m["pos"])
            win = np.asarray(arr[:, y0:y0 + c, x0:x0 + c])
            x, _ = make_channels(win[0], win[1], m["meta"], x0, y0)
            y = win[2].astype(np.float32)                                            # 訓練目標=標註者聯集
        else:
            d = self.obs[o]
            full, _ = prepare(read_gray(d["path"]))
            ym = mu.decode(d["union"]) if d["union"] is not None else np.zeros((SIZE, SIZE), np.uint8)
            ys, xs = np.nonzero(ym)
            pos = list(zip(ys[::50], xs[::50]))
            y0, x0 = self._window(rng, pos)
            x, y = full[:, y0:y0 + c, x0:x0 + c], ym[y0:y0 + c, x0:x0 + c].astype(np.float32)
        if self.augment:
            # 資料增強：隨機旋轉 0/90/180/270 度+隨機左右翻轉（細絲沒有固定方向，所以安全）
            k = int(rng.integers(4))
            x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k)
            if rng.random() < 0.5:
                x, y = x[:, :, ::-1], y[:, ::-1]
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())[None]


# ---- model
def build_model(encoder="resnet34", pretrained=True):
    """U-Net（segmentation_models_pytorch）：編碼器用 ResNet-34，pretrained=True 時載入 ImageNet 權重"""
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder, encoder_weights="imagenet" if pretrained else None,
                    in_channels=3, classes=1)


def dice_bce(logits, y):
    """訓練 loss=BCE（逐像素對錯）+ soft Dice（整體重疊；細絲像素少時比 BCE 穩定）"""
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)   # +1 避免除以 0
    return bce + dice.mean()


@torch.no_grad()
def predict_prob(model, g, device, tta=True):
    """整張 2048×2048 推論 -> 機率圖（float32）與日面遮罩"""
    model.eval()
    x, inside = prepare(g)
    t = torch.from_numpy(x)[None].to(device)
    amp = device.type == "cuda"                       # GPU 上用混合精度，較快、較省記憶體
    with torch.autocast(device.type, enabled=amp):
        p = torch.sigmoid(model(t).float())
        if tta:
            p = p + torch.sigmoid(model(t.flip(-1)).float()).flip(-1)
            p = p + torch.sigmoid(model(t.flip(-2)).float()).flip(-2)
            p = p / 3
    return p[0, 0].float().cpu().numpy() * inside, inside


def instances(prob, thr=0.5, min_area=100):
    """機率圖 -> 細絲實例：大於門檻 -> 8 連通區塊 -> 丟掉面積 < min_area 的小塊"""
    b = (prob > thr).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    out = []
    for k in range(1, n):                             # 0 是背景
        if stats[k, cv2.CC_STAT_AREA] < min_area:
            continue
        m = np.asfortranarray((lab == k).astype(np.uint8))
        out.append(rle_text(mu.encode(m)))
    return out


def final_mask(prob, thr=0.5, min_area=100):
    """和 instances 留下的像素完全相同的二值遮罩（Dice 用它算，確保 Dice 與 PQ 評的是同一份預測）"""
    b = (prob > thr).astype(np.uint8)
    if min_area <= 0:
        return b.astype(bool)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return keep[lab]


# ---- metric
def _as_rle(rles):
    """RLE 文字 -> pycocotools 需要的 dict 格式"""
    return [{"size": [SIZE, SIZE], "counts": r.encode("ascii") if isinstance(r, str) else r}
            for r in rles]


def evaluate_pq(gt_map, pred_map, thr=PQ_THR):
    """Panoptic Quality，算法與主辦方的 self-evaluation notebook 相同"""
    tp_iou, fp, fn = [], 0, 0
    frag = merge = n_gt = 0
    for ann_img, gt in gt_map.items():
        pr = pred_map.get(obs_of(ann_img), [])
        n_gt += len(gt)
        if not gt:                                    # 這位標註者沒畫任何細絲：預測全是 FP
            fp += len(pr)
            continue
        if not pr:                                    # 沒有預測：細絲全是 FN
            fn += len(gt)
            continue
        iou = np.asarray(mu.iou(_as_rle(gt), _as_rle(pr), [0] * len(pr)), np.float64)   # (細絲數, 預測數)
        hit = iou > thr
        tp_iou.extend(iou[hit].tolist())
        fp += int((hit.sum(0) == 0).sum())            # 沒配到任何細絲的預測
        fn += int((hit.sum(1) == 0).sum())            # 沒配到任何預測的細絲
        # 診斷用：一條細絲被多個預測碰到（切斷）／一個預測碰到多條細絲（黏在一起）
        touch = iou > 0.05
        frag += int((touch.sum(1) > 1).sum())
        merge += int((touch.sum(0) > 1).sum())
    tp = len(tp_iou)
    den = tp + 0.5 * fp + 0.5 * fn
    s = float(sum(tp_iou))
    return dict(pq=s / den if den else 0.0, sq=s / tp if tp else 0.0, rq=tp / den if den else 0.0,
                tp=tp, fp=fp, fn=fn,
                frag_rate=frag / max(n_gt, 1), merged_preds=merge)


def _inter(a_rles, b_rles):
    """兩組 RLE 兩兩之間的交集面積（len(a) × len(b)），由 IoU 和面積反推"""
    if not a_rles or not b_rles:
        return np.zeros((len(a_rles), len(b_rles)))
    iou = np.asarray(mu.iou(a_rles, b_rles, [0] * len(b_rles)), np.float64)
    aa = np.asarray(mu.area(a_rles), np.float64)[:, None]
    bb = np.asarray(mu.area(b_rles), np.float64)[None, :]
    return iou * (aa + bb) / (1 + iou)


def error_breakdown(probs, obs, thr=0.5, min_area=100, iou_thr=PQ_THR):
    """PQ 輸在哪裡？把每個 FP 預測和每條 FN 細絲分類（和 PQ 一樣對每位標註者分開算）"""
    fp, fn = Counter(), Counter()
    spur_area, tp = [], 0
    for o, p in probs.items():
        pred = _as_rle(instances(p.astype(np.float32) / 255, thr, min_area))
        allgt = [r for rl in obs[o]["annotators"].values() for r in rl]     # 所有標註者的細絲
        inter_all = _inter(pred, allgt) if pred else None
        parea = np.asarray(mu.area(pred), np.float64) if pred else np.zeros(0)
        for a, gt in obs[o]["annotators"].items():
            gt = list(gt)
            if not pred:
                fn["missed"] += len(gt)
                continue
            if not gt:
                for j in range(len(pred)):
                    on_any = inter_all is not None and inter_all.shape[1] and (inter_all[j] / parea[j] > 0.3).any()
                    fp["other_ann" if on_any else "spurious"] += 1
                continue
            iou = np.asarray(mu.iou(gt, pred, [0] * len(pred)), np.float64)
            inter = _inter(gt, pred)
            garea = np.asarray(mu.area(gt), np.float64)[:, None]
            touch = (inter / parea[None, :] > 0.3) | (inter / garea > 0.1)
            hit = iou > iou_thr
            tp += int(hit.sum())
            n_touch_g = touch.sum(1)                  # 每條細絲被幾個預測碰到
            for j in np.nonzero(hit.sum(0) == 0)[0]:  # 每個 FP 預測
                g_on = np.nonzero(touch[:, j])[0]
                if len(g_on):
                    fp["fragment" if (n_touch_g[g_on] >= 2).any() else "partial"] += 1
                elif (inter_all[j] / parea[j] > 0.3).any():
                    fp["other_ann"] += 1
                else:
                    fp["spurious"] += 1
                    spur_area.append(parea[j])
            for i in np.nonzero(hit.sum(1) == 0)[0]:  # 每條 FN 細絲
                k = int(n_touch_g[i])
                fn["split" if k >= 2 else "partial" if k == 1 else "missed"] += 1
    den = tp + 0.5 * sum(fp.values()) + 0.5 * sum(fn.values())
    rows = [("TP", "matched", tp, tp / den)]
    rows += [("FP", k, fp[k], 0.5 * fp[k] / den) for k in ("fragment", "partial", "other_ann", "spurious")]
    rows += [("FN", k, fn[k], 0.5 * fn[k] / den) for k in ("split", "partial", "missed")]
    return dict(rows=rows, spurious_area_median=float(np.median(spur_area)) if spur_area else None,
                spurious_area_p90=float(np.percentile(spur_area, 90)) if spur_area else None)


def _decode(rles):
    """一組 RLE 合併後解碼成一張布林遮罩（空的就回傳全 False）"""
    if not rles:
        return np.zeros((SIZE, SIZE), bool)
    r = mu.merge(list(rles)) if len(rles) > 1 else rles[0]
    return mu.decode(r).astype(bool)


def evaluate_dice(probs, obs, thr=0.5, min_area=100, per_image=False):
    """像素層級 Dice=2×|預測∩答案| / (|預測|+|答案|)；用的像素和 PQ 的實例完全相同（final_mask）"""
    I = S = Ia = Sa = 0.0
    rows = []
    for o, p in probs.items():
        pm = final_mask(p.astype(np.float32) / 255, thr, min_area)
        d = obs[o]
        u = mu.decode(d["union"]).astype(bool) if d["union"] is not None else np.zeros((SIZE, SIZE), bool)
        i, s = float((pm & u).sum()), float(pm.sum() + u.sum())
        I += i; S += s
        for gt in d["annotators"].values():           # 每位標註者分開
            g = _decode(list(gt))
            Ia += float((pm & g).sum()); Sa += float(pm.sum() + g.sum())
        rows.append(dict(observation=o, dice=2 * i / s if s else 1.0,
                         pred_px=int(pm.sum()), gt_union_px=int(u.sum()), n_annotators=len(d["annotators"])))
    out = dict(dice=2 * I / S if S else 1.0,
               dice_img=float(np.mean([r["dice"] for r in rows])) if rows else 0.0,
               dice_ann=2 * Ia / Sa if Sa else 1.0)
    if per_image:
        out["per_image"] = rows
    return out


def gt_map_for(obs, ids):
    """把指定觀測的標註整理成 evaluate_pq 要的格式 {標註者影像 id: [RLE 文字, ...]}"""
    return {a: [rle_text(r) for r in rl] for o in ids for a, rl in obs[o]["annotators"].items()}


def inter_annotator_pq(obs, ids=None):
    """人類參考值：在多人標註的影像上，把標註者 B 當「預測」、A 當「答案」算 PQ"""
    gt, pred = {}, {}
    for o in (ids or obs):
        anns = list(obs[o]["annotators"].items())
        if len(anns) < 2:
            continue
        (a1, r1), (_, r2) = anns[0], anns[1]
        gt[a1] = [rle_text(r) for r in r1]
        pred[o] = [rle_text(r) for r in r2]
    if not gt:
        return None
    r = evaluate_pq(gt, pred)
    r["n_images"] = len(gt)
    return r


# ---- train
def make_logger(path):
    """回傳一個 log 函式：印在螢幕上（加時間），同時寫進文字檔，關掉終端機也留得住"""
    def log(*a):
        s = " ".join(str(x) for x in a)
        stamp = time.strftime("%m-%d %H:%M:%S")
        print(f"[{stamp}] {s}", flush=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"[{stamp}] {s}\n")
    return log


def set_seed(s):
    """固定所有亂數種子，讓結果可重現"""
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def train(obs, train_ids, val_ids, out_dir, encoder="resnet34", pretrained=True, epochs=20,
          crop=512, per_image=4, batch_size=8, lr=3e-4, workers=2, seed=0,
          eval_every=5, eval_limit=None, thr=0.5, min_area=100, cache_dir=None, log=print,
          device=None, resume=False):
    """訓練 U-Net"""
    os.makedirs(out_dir, exist_ok=True)
    set_seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(encoder, pretrained).to(device)
    ds = CropDataset(obs, train_ids, crop, per_image, seed=seed, cache_dir=cache_dir)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=workers,
                                     drop_last=len(ds) >= batch_size, pin_memory=device.type == "cuda",
                                     persistent_workers=workers > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # 學習率：前 100 步線性暖身，之後依餘弦曲線逐漸降到 0
    total = epochs * max(len(dl), 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s / total, 1))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")   # 混合精度訓練用
    hist, best, start = [], -1.0, 1
    ckpt_path = os.path.join(out_dir, "checkpoint.pt")
    if resume and os.path.exists(ckpt_path):        # 從中斷處接續
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        hist, best, start = ck["hist"], ck["best"], ck["epoch"] + 1
        log(f"resumed from {ckpt_path}: epoch {ck['epoch']} done, best val PQ {best:.4f}")
    log(f"device={device} | train obs={len(train_ids)} val obs={len(val_ids)} | "
        f"{len(dl)} steps/epoch x {epochs} epochs")
    for ep in range(start, epochs + 1):
        model.train()
        t0, tot, n, di, ds_ = time.time(), 0.0, 0, 0.0, 0.0
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(x).float()
                loss = dice_bce(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(x); n += len(x)
            with torch.no_grad():                     # 訓練裁切上的硬 Dice（logit > 0 ⇔ 機率 > 0.5）
                pb = (logits.detach() > 0).float()
                di += float((pb * y).sum()); ds_ += float(pb.sum() + y.sum())
        rec = dict(epoch=ep, loss=tot / max(n, 1), train_dice=2 * di / ds_ if ds_ else 1.0,
                   sec=round(time.time() - t0, 1))
        if ep % eval_every == 0 or ep == epochs:      # 定期驗證
            ids = val_ids[:eval_limit] if eval_limit else val_ids
            t1 = time.time()
            rec.update({f"val_{k}": v for k, v in
                        evaluate_model(model, obs, ids, device, thr, min_area, tta=False).items()})
            rec["eval_sec"] = round(time.time() - t1, 1)
            if rec["val_pq"] > best:                  # 驗證 PQ 創新高就存成 best.pt
                best = rec["val_pq"]
                torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))
                rec["saved_best"] = True
        hist.append(rec)
        log(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
        torch.save(model.state_dict(), os.path.join(out_dir, "last.pt"))
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), hist=hist, best=best, epoch=ep), ckpt_path)
        json.dump(hist, open(os.path.join(out_dir, "history.json"), "w"), indent=1)
    return model, hist


def load_model(weights_path, encoder="resnet34", device=None):
    """載入已訓練好的 baseline（例如 runs/A_unet_resnet34_fold0/best.pt），回傳可直接推論的模型"""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(encoder, pretrained=False).to(device)     # 權重馬上會被覆蓋，不用下載 ImageNet
    sd = torch.load(weights_path, map_location=device)
    if isinstance(sd, dict) and "model" in sd and "opt" in sd:    # 也接受 checkpoint.pt
        sd = sd["model"]
    model.load_state_dict(sd)
    return model


def freeze_backbone(model, parts=("encoder", "decoder", "segmentation_head")):
    """凍結 U-Net 的指定部分（不再更新權重），回傳 (可訓練參數數, 總參數數)"""
    for name in parts:
        for p in getattr(model, name).parameters():
            p.requires_grad = False
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    return n_train, n_all


def keep_frozen_bn_eval(model, parts=("encoder", "decoder", "segmentation_head")):
    """讓凍結部分的 BatchNorm 維持推論模式（不更新統計值），否則凍結了權重、統計值還是會偷偷改變"""
    for name in parts:
        for m in getattr(model, name).modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()


def cache_probs(model, obs, ids, device, tta=True):
    """對指定影像推論一次，存成 {觀測: uint8 機率圖 (0–255)}；之後換門檻、min_area 不用重跑模型"""
    out = {}
    for o in ids:
        p, _ = predict_prob(model, read_gray(obs[o]["path"]), device, tta)
        out[o] = (p * 255).round().astype(np.uint8)
    return out


def evaluate_probs(probs, obs, thr=0.5, min_area=100, dice=True):
    """由機率圖算 PQ／SQ／RQ（實例層級），dice=True 時再加上 Dice（像素層級，見 evaluate_dice）"""
    pred = {o: instances(p.astype(np.float32) / 255, thr, min_area) for o, p in probs.items()}
    res = evaluate_pq(gt_map_for(obs, list(probs)), pred)
    if dice:
        res.update(evaluate_dice(probs, obs, thr, min_area))
    return res


def evaluate_model(model, obs, ids, device, thr=0.5, min_area=100, tta=True):
    """推論+評分一次完成（訓練中定期驗證用）"""
    return evaluate_probs(cache_probs(model, obs, ids, device, tta), obs, thr, min_area)


# ---- outputs
def overlay(g, gt_mask, pred_rles, path):
    """存一張三格對照圖：原圖｜正確答案（綠色）｜預測的每條細絲（隨機顏色），縮成 1/3 大小"""
    rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    a = rgb.copy(); a[gt_mask > 0] = (0.4 * a[gt_mask > 0] + [0, 150, 0]).astype(np.uint8)
    b = rgb.copy()
    rng = np.random.default_rng(0)
    for r in pred_rles:
        m = mu.decode({"size": [SIZE, SIZE], "counts": r.encode("ascii")}) > 0
        b[m] = (0.4 * b[m] + rng.integers(80, 255, 3) * 0.6).astype(np.uint8)
    fig = np.concatenate([rgb, a, b], 1)
    cv2.imwrite(path, cv2.resize(fig, (fig.shape[1] // 3, fig.shape[0] // 3)))


def write_submission(model, test_dir, path, device, thr=0.5, min_area=100):
    """對測試影像推論並寫成 Kaggle 提交檔（欄位 filament_id, segmentation_rle），回傳 (影像數, 細絲數)"""
    files = sorted(glob.glob(os.path.join(test_dir, "*.jpeg")) + glob.glob(os.path.join(test_dir, "*.jpg")))
    n = 0
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["filament_id", "segmentation_rle"])
        for f in files:
            stem = os.path.splitext(os.path.basename(f))[0]
            p, _ = predict_prob(model, read_gray(f), device)
            for k, r in enumerate(instances(p, thr, min_area)):
                w.writerow([f"{stem}_{k}", r]); n += 1
    return len(files), n
