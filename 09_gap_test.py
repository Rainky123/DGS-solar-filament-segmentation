"""人工斷口測試。

在驗證集挑出夠長的細絲，把中間一段（長度 g）換成附近的背景，
再看模型能不能把兩側預測成同一條。每個模型用的細絲和斷口都一樣。

    python 09_gap_test.py --data_root DATA --preview 12        # 先看斷口長什麼樣子
    python 09_gap_test.py --data_root DATA --dir_dir DIRS --gpu 0 --runs RUN1 RUN2 ...
    python 09_gap_test.py --summarize_only

bridged: 斷口兩側是否被同一個預測實例蓋住（各 25% 以上）
matched: 是否仍有預測和整條細絲 IoU > 0.5
gap_fill: 斷口內被預測成細絲的比例
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import pandas as pd
import torch
from pycocotools import mask as mu

import analysis_common as ac
import dgs_model as dm
import filament_baseline as fb

ap = argparse.ArgumentParser()
ap.add_argument("--data_root")
ap.add_argument("--runs", nargs="*", default=[])
ap.add_argument("--dir_dir", default=None, help="方向圖（只有 oracle 版本需要）")
ap.add_argument("--ckpt", default="best.pt")
ap.add_argument("--gaps", default="32,64,96", help="斷口長度（原解析度像素，沿骨架量）；DGS 前後各看 64 px")
ap.add_argument("--margin", type=int, default=48, help="斷口兩側至少要留下的細絲長度（px）")
ap.add_argument("--radius", type=int, default=30, help="斷口範圍：離骨架多遠以內的細絲像素要塗掉（px）")
ap.add_argument("--per_image", type=int, default=6, help="每張影像最多挖幾條細絲（同時挖，彼此離得夠遠）")
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--n_folds", type=int, default=3)
ap.add_argument("--limit", type=int, default=0, help="只用前 N 張驗證影像（測試用）")
ap.add_argument("--no_tta", action="store_true")
ap.add_argument("--n_figures", type=int, default=8)
ap.add_argument("--fig_gap", type=int, default=0, help="範例圖用哪個斷口長度（預設=最長的）")
ap.add_argument("--only", default="", help="只處理這些細絲（逗號分隔的 觀測:ann_id），用來畫指定的範例圖；"
                                          "挑選與塗法和完整測試相同（--gaps 要與完整測試一致）")
ap.add_argument("--preview", type=int, default=0, help="只輸出前 N 條細絲的斷口預覽圖，不跑模型")
ap.add_argument("--out", default="analysis/gap")
ap.add_argument("--summarize_only", action="store_true")
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--gate", action="store_true",
                help="另外量 DGS 的閘門 c0（F' = F + c0·WΔ）在斷口、細絲其他部分、背景的平均值（只適用 DGS 模型，會自動用 --no_tta）")
args = ap.parse_args()
GAPS = [int(x) for x in args.gaps.split(",")]
if args.gate:
    args.no_tta = True                                # 閘門要從單次推論讀出，TTA 會做三次
HALF = max(GAPS) // 2 + args.radius + 30            # 每個斷口周圍處理的視窗半徑（含取背景的環）
os.makedirs(args.out, exist_ok=True)
log = fb.make_logger(os.path.join(args.out, "log.txt"))


# ---- 挑細絲（與模型無關，固定）
def select_targets(obs, va, index):
    """每張影像取第一位標註者，挑長度 ≥ 最長斷口+兩側 margin 的細絲，由長到短，"""
    need = max(GAPS) + 2 * args.margin
    targets = {}
    for o in va:
        iid = sorted(obs[o]["annotators"])[0]
        cand = []
        for f in index.get(iid, []):
            feat = ac.spine_features(f["spine"])
            if feat and feat["length"] >= need:
                cand.append((feat["length"], f, feat))
        chosen = []
        for _, f, feat in sorted(cand, key=lambda x: -x[0]):
            pts, s = ac.resample(f["spine"])
            c = s[-1] / 2
            jc = int(np.argmin(np.abs(s - c)))
            ctr = pts[jc]
            tan = pts[min(jc + 5, len(pts) - 1)] - pts[max(jc - 5, 0)]       # 斷口中心的切線 -> 法線（取背景用）
            tan = tan / (np.hypot(*tan) + 1e-6)
            normal = np.array([-tan[1], tan[0]])
            if any(np.hypot(*(ctr - t["ctr"])) < 2 * HALF for t in chosen):
                continue
            # 視窗內每個像素到骨架最近點的 (弧長, 距離)：決定哪些像素屬於斷口
            x0, y0 = int(ctr[0]) - HALF, int(ctr[1]) - HALF
            yy, xx = np.mgrid[y0:y0 + 2 * HALF, x0:x0 + 2 * HALF]
            near = np.hypot(*(pts - ctr).T) <= 3 * HALF             # 只有中心附近的骨架點可能是最近點（加速）
            ws, wd = ac.nearest_on_spine(np.stack([xx.ravel(), yy.ravel()], 1), pts[near], s[near])
            # 這條細絲（這位標註者畫的）自己的像素與其弧長：判斷斷口兩側用
            m = mu.decode(f["rle"]).astype(bool)
            fy, fx = np.nonzero(m)
            fs, _ = ac.nearest_on_spine(np.stack([fx, fy], 1), pts, s)
            chosen.append(dict(observation=o, annotator=iid, ann_id=f["id"], ctr=ctr, c=c, x0=x0, y0=y0, normal=normal,
                               ws=ws.reshape(2 * HALF, 2 * HALF), wd=wd.reshape(2 * HALF, 2 * HALF),
                               fy=fy.astype(np.int16), fx=fx.astype(np.int16), fs=fs, length=feat["length"], axis_dev=feat["axis_dev"],
                               diag_frac=feat["diag_frac"]))
            if len(chosen) >= args.per_image:
                break
        if chosen:
            targets[o] = chosen
    return targets


def window(arr, t):
    """取出 t 的視窗（超出影像邊界的部分自動裁掉），回傳 (視窗陣列, 視窗內對應的切片)"""
    y0, x0 = t["y0"], t["x0"]
    ya, xa = max(y0, 0), max(x0, 0)
    yb, xb = min(y0 + 2 * HALF, fb.SIZE), min(x0 + 2 * HALF, fb.SIZE)
    return arr[ya:yb, xa:xb], (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))


# ---- 塗斷口
def paint(gray, ts, g, union_d, union_far):
    """回傳挖了斷口的影像（uint8）與每條細絲的斷口遮罩（視窗座標）"""
    out = gray.astype(np.float32).copy()
    masks = []
    for t in ts:
        sub, sl = window(out, t)
        u_d, _ = window(union_d, t)
        u_far, _ = window(union_far, t)
        ws, wd = t["ws"][sl], t["wd"][sl]
        # 斷口範圍內的細絲像素；兩端各多 3 px，讓漸變之後「完全換成背景」的長度正好是 g
        M = (np.abs(ws - t["c"]) <= g / 2 + 3) & (wd <= args.radius) & u_d
        M = cv2.dilate(M.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0       # 多塗 1 px，連暗邊一起蓋掉
        ring = cv2.dilate(M.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) > 0
        bg = ring & ~M & ~u_far & (sub > 30)                                    # 附近、不在任何細絲上、在日面內
        if bg.sum() < 50:
            bg = ring & ~M & (sub > 30)
        mean, std = (float(sub[bg].mean()), float(sub[bg].std())) if bg.any() else (float(sub.mean()), 1.0)
        # 填入的內容：把同樣形狀的區域，沿細絲的法線方向平移到旁邊、沒有細絲的地方，複製那裡的真實背景紋理，
        # 再把亮度平均調成斷口周圍背景的平均（比人工雜訊自然）。試 ±60…±140 px，挑亮度最接近的；都不行才用平滑雜訊。
        ty, tx = np.nonzero(M)
        gy, gx = ty + t["y0"] + sl[0].start, tx + t["x0"] + sl[1].start          # 整張影像座標
        best = None
        for d in (60, -60, 80, -80, 100, -100, 120, -120, 140, -140):
            oy = np.round(gy + d * t["normal"][1]).astype(int)
            ox = np.round(gx + d * t["normal"][0]).astype(int)
            if oy.min() < 0 or ox.min() < 0 or oy.max() >= fb.SIZE or ox.max() >= fb.SIZE:
                continue
            if union_far[oy, ox].any():
                continue
            v = gray[oy, ox].astype(np.float32)
            if (v <= 30).any():
                continue
            if best is None or abs(v.mean() - mean) < abs(best[1].mean() - mean):
                best = (d, v)
        fill = sub.copy()
        if best is not None:
            fill[ty, tx] = best[1] + (mean - best[1].mean())
        else:
            rng = np.random.default_rng(ac.stable_seed(t["observation"], t["ann_id"], g))
            nz = cv2.GaussianBlur(rng.standard_normal(sub.shape).astype(np.float32), (0, 0), 3.0)
            nz = (nz - nz.mean()) / (nz.std() + 1e-6)
            fill = mean + std * nz
        t.setdefault("fill_src", {})[g] = None if best is None else int(best[0])
        alpha = np.clip(cv2.distanceTransform(M.astype(np.uint8), cv2.DIST_L2, 3) / 3.0, 0, 1)
        sub[:] = alpha * fill + (1 - alpha) * sub
        core = (np.abs(ws - t["c"]) <= g / 2) & (wd <= args.radius) & u_d      # 斷口本身（判定 gap_fill 用）
        masks.append((core, sl))
    return np.clip(out, 0, 255).round().astype(np.uint8), masks


# ---- 判定
def judge(lab, prob, thr, t, g, gapmask):
    """bridged／matched／gap_fill（見檔案開頭說明）"""
    side_a = t["fs"] < t["c"] - g / 2
    side_b = t["fs"] > t["c"] + g / 2
    la, lb = lab[t["fy"][side_a], t["fx"][side_a]], lab[t["fy"][side_b], t["fx"][side_b]]
    n = int(lab.max()) + 1
    ca = np.bincount(la, minlength=n) / max(len(la), 1)
    cb = np.bincount(lb, minlength=n) / max(len(lb), 1)
    ca[0] = cb[0] = 0
    bridged = bool(((ca >= 0.25) & (cb >= 0.25)).any())
    lf = lab[t["fy"], t["fx"]]
    inter = np.bincount(lf, minlength=n).astype(np.float64)
    inter[0] = 0
    area = np.bincount(lab.ravel(), minlength=n).astype(np.float64)
    iou = inter / np.maximum(area + len(lf) - inter, 1)
    iou[0] = 0
    fill = np.nan
    if gapmask is not None:
        M, sl = gapmask
        fm = np.zeros((2 * HALF, 2 * HALF), bool)
        ok = (t["fy"] - t["y0"] >= 0) & (t["fy"] - t["y0"] < 2 * HALF) & (t["fx"] - t["x0"] >= 0) & (t["fx"] - t["x0"] < 2 * HALF)
        fm[t["fy"][ok] - t["y0"], t["fx"][ok] - t["x0"]] = True
        fm = fm[sl] & M
        if fm.any():
            psub, _ = window(prob, t)
            fill = float((psub[fm].astype(np.float32) / 255 > thr).mean())
    return bridged, bool(iou.max() > fb.PQ_THR), float(iou.max()), fill


# ---- 圖
def crop_rgb(img, t):
    sub, _ = window(img, t)
    return cv2.cvtColor(sub, cv2.COLOR_GRAY2BGR) if sub.ndim == 2 else sub.copy()


def overlay(gray, lab, t):
    """灰階+預測實例（半透明）+這條細絲的輪廓（綠）"""
    base = crop_rgb(gray, t)
    l, _ = window(lab, t)
    fm = np.zeros(gray.shape, np.uint8)
    fm[t["fy"], t["fx"]] = 1
    f, _ = window(fm, t)
    ids, cnt = np.unique(l[(f > 0) & (l > 0)], return_counts=True)
    order = ids[np.argsort(-cnt)]
    palette = [(230, 110, 20), (40, 40, 230), (30, 210, 240), (200, 40, 200)]      # BGR：藍、紅、黃、洋紅
    col = np.full((int(lab.max()) + 1, 3), 200, np.uint8)
    for k, i in enumerate(order):
        col[i] = palette[min(k, len(palette) - 1)]
    m = l > 0
    base[m] = (0.45 * base[m] + 0.55 * col[l[m]]).astype(np.uint8)
    cnts, _ = cv2.findContours(f, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(base, cnts, -1, (0, 255, 0), 1)
    return base


def save_panel(path, imgs, titles):
    size = 2 * HALF
    tiles = []
    for im, ti in zip(imgs, titles):
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_NEAREST) if im.shape[:2] != (size, size) else im
        im = cv2.resize(im, (size * 2, size * 2), interpolation=cv2.INTER_NEAREST)
        cv2.putText(im, ti, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1, cv2.LINE_AA)
        tiles.append(im)
    cv2.imwrite(path, np.concatenate(tiles, 1))


# ---- 閘門 c0（--gate）
def gate_map(model, cfg):
    """剛做完的那一次推論裡，DGS 用的閘門 c0（1/4 解析度，(512, 512)）"""
    path = cfg.get("path")
    if path in ("ours", "learned", "oracle_dir"):                 # oracle_dir 的閘門=預測的信心
        d = model.last_dir
    elif path == "gradient":
        d = model._grad_field
    elif path == "oracle":
        d = model.oracle
    else:
        return np.ones((dm.G, dm.G), np.float32)
    d = d[0].float()
    return torch.sqrt((d ** 2).sum(0) + 1e-12).clamp(max=1).cpu().numpy()


def gate_cells(t, g, core, union_far, gray):
    """斷口、同一條細絲離斷口較遠的部分、附近背景，各自對應到 1/4 解析度的哪些格子"""
    M, sl = core
    ty, tx = np.nonzero(M)
    gy, gx = ty + t["y0"] + sl[0].start, tx + t["x0"] + sl[1].start
    side = np.abs(t["fs"] - t["c"]) > g / 2 + 8
    by, bx = np.nonzero(~window(union_far, t)[0] & (window(gray, t)[0] > 30))
    by, bx = by + t["y0"] + sl[0].start, bx + t["x0"] + sl[1].start
    q = lambda yy, xx: (np.asarray(yy) // dm.GRID, np.asarray(xx) // dm.GRID)
    return q(gy, gx), q(t["fy"][side].astype(int), t["fx"][side].astype(int)), q(by, bx)


def cmean(cmap, cells):
    return float(cmap[cells].mean()) if len(cells[0]) else np.nan


def gate_row(t, g, core, union_far, gray, cmap_c, cmap_g):
    """c0 的平均：原圖上斷口位置（仍是細絲）、挖斷口後的斷口、挖斷口後細絲的其他部分、附近背景"""
    cg, cs, cb = gate_cells(t, g, core, union_far, gray)
    return dict(c0_clean_gap=round(cmean(cmap_c, cg), 4), c0_gap=round(cmean(cmap_g, cg), 4),
                c0_side=round(cmean(cmap_g, cs), 4), c0_bg=round(cmean(cmap_g, cb), 4))


# ---- 每個 run
def run_one(run_dir, obs, targets, unions):
    name = os.path.basename(os.path.normpath(run_dir))
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    model_name, seed, epochs = ac.run_label(cfg)
    thr, ma = ac.best_setting(run_dir, args.ckpt)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    model, _, kind = ac.load_run(run_dir, args.ckpt, device)
    saved = None if args.no_tta else ac.load_saved_probs(run_dir, args.ckpt)   # 存的機率圖是 TTA 版
    figdir = os.path.join(args.out, "figures", name)
    os.makedirs(figdir, exist_ok=True)
    log(f"== {name} | model {model_name} seed {seed} ep {epochs} | thr {thr} min_area {ma} | "
        f"{sum(map(len, targets.values()))} filaments in {len(targets)} images | gaps {GAPS}")
    rows, nfig, t0 = [], 0, time.time()
    for k, (o, ts) in enumerate(targets.items()):
        gray = fb.read_gray(obs[o]["path"])
        ot = ac.oracle_field(cfg, args.dir_dir, o)
        pc = saved[o] if saved is not None and o in saved.files else \
            ac.predict_u8(model, kind, gray, device, not args.no_tta, ot)
        cmap_c = gate_map(model, cfg) if args.gate else None
        lab_c = ac.label_instances(pc, thr, ma)
        union_d, union_far = unions(o)
        res = {}
        for g in GAPS:
            img, masks = paint(gray, ts, g, union_d, union_far)
            pg = ac.predict_u8(model, kind, img, device, not args.no_tta, ot)
            lab_g = ac.label_instances(pg, thr, ma)
            cmap_g = gate_map(model, cfg) if args.gate else None
            res[g] = (img, lab_g)
            for t, gm in zip(ts, masks):
                cb, cm, ci, cf = judge(lab_c, pc, thr, t, g, gm)
                gb, gmt, gi, gf = judge(lab_g, pg, thr, t, g, gm)
                rows.append(dict(run=name, model=model_name, seed=seed, epochs=epochs, observation=o,
                                 ann_id=t["ann_id"], gap=g, length=round(t["length"], 1),
                                 axis_dev=round(t["axis_dev"], 2), diag_frac=round(t["diag_frac"], 3),
                                 clean_bridged=cb, clean_matched=cm, clean_iou=round(ci, 4), clean_fill=cf,
                                 gap_bridged=gb, gap_matched=gmt, gap_iou=round(gi, 4), gap_fill=gf,
                                 **(gate_row(t, g, gm, union_far, gray, cmap_c, cmap_g) if args.gate else {})))
        for t in ts:                                     # 範例圖：每個模型都是同樣幾條細絲
            if nfig >= args.n_figures:
                break
            gmax = args.fig_gap or max(GAPS)
            img, lab_g = res[gmax]
            save_panel(os.path.join(figdir, f"{o}_{t['ann_id']}.png"),
                       [crop_rgb(gray, t), crop_rgb(img, t), overlay(gray, lab_c, t), overlay(img, lab_g, t)],
                       ["original", f"gap {gmax}px", "pred (original)", f"pred (gap {gmax}px)"])
            nfig += 1
        if (k + 1) % 25 == 0:
            log(f"  {k + 1}/{len(targets)} images ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, f"{name}_gap.csv"), index=False)
    for g in GAPS:
        d = df[df.gap == g]
        log(f"  gap {g:3d}px | n {len(d)} | bridged clean {d.clean_bridged.mean():.3f} -> gap {d.gap_bridged.mean():.3f} | "
            f"matched clean {d.clean_matched.mean():.3f} -> gap {d.gap_matched.mean():.3f} | gap_fill {d.gap_fill.mean():.3f}")
    log(f"  done ({time.time() - t0:.0f}s)")


# ---- 彙整
def stats(d):
    kb = d[d.clean_bridged]
    km = d[d.clean_matched]
    return dict(n=len(d), clean_bridged=d.clean_bridged.mean(), gap_bridged=d.gap_bridged.mean(),
                kept_bridged=kb.gap_bridged.mean() if len(kb) else np.nan,
                clean_matched=d.clean_matched.mean(), gap_matched=d.gap_matched.mean(),
                kept_matched=km.gap_matched.mean() if len(km) else np.nan, gap_fill=d.gap_fill.mean(),
                **({c: d[c].mean() for c in ("c0_clean_gap", "c0_gap", "c0_side", "c0_bg")} if "c0_gap" in d else {}))


def summarize():
    df = ac.read_run_tables(args.out, "gap")
    if df.empty:
        log("no *_gap.csv found")
        return
    rows = []
    for (run, model, seed, epochs, gap), d in df.groupby(["run", "model", "seed", "epochs", "gap"]):
        base = dict(run=run, model=model, seed=seed, epochs=epochs, gap=gap)
        rows.append(dict(base, subset="全部", **stats(d)))
        rows.append(dict(base, subset="斜向（axis_dev≥22.5°）", **stats(d[d.axis_dev >= 22.5])))
        rows.append(dict(base, subset="接近軸向（<22.5°）", **stats(d[d.axis_dev < 22.5])))
    by_run = pd.DataFrame(rows)
    by_run.to_csv(os.path.join(args.out, "summary_by_run.csv"), index=False)
    metrics = ["clean_bridged", "gap_bridged", "kept_bridged", "clean_matched", "gap_matched", "kept_matched", "gap_fill"]
    metrics += [c for c in ("c0_clean_gap", "c0_gap", "c0_side", "c0_bg") if c in by_run]
    by_model = by_run.groupby(["model", "epochs", "gap", "subset"], sort=False).agg(
        n_seeds=("seed", "nunique"), n=("n", "mean"), **{m: (m, "mean") for m in metrics},
        kept_bridged_min=("kept_bridged", "min"), kept_bridged_max=("kept_bridged", "max")).reset_index()
    by_model.to_csv(os.path.join(args.out, "summary_by_model.csv"), index=False)
    ours = by_run[by_run.model == "ours"].set_index(["seed", "epochs", "gap", "subset"])
    pr = []
    for _, r in by_run[by_run.model != "ours"].iterrows():
        key = (r.seed, r.epochs, r.gap, r.subset)
        if key in ours.index:
            o = ours.loc[key]
            pr.append(dict(vs=r.model, seed=r.seed, epochs=r.epochs, gap=r.gap, subset=r.subset, n=r.n,
                           d_kept_bridged=o.kept_bridged - r.kept_bridged, d_gap_bridged=o.gap_bridged - r.gap_bridged,
                           d_gap_matched=o.gap_matched - r.gap_matched))
    paired = pd.DataFrame(pr)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("# 人工斷口測試\n\nbridged=斷口兩側被同一個預測實例蓋住；kept=原圖接得起來的細絲中，挖斷口後仍接得起來的比例；"
                "matched=仍有預測 IoU>0.5。\n\n## 各模型（seed 平均）\n\n" + ac.md_table(by_model) + "\n\n")
        if len(paired):
            paired.to_csv(os.path.join(args.out, "paired_vs_ours.csv"), index=False)
            pm = paired.groupby(["vs", "epochs", "gap", "subset"], sort=False).agg(
                n_seeds=("seed", "nunique"), d_kept_bridged=("d_kept_bridged", "mean"),
                d_min=("d_kept_bridged", "min"), d_max=("d_kept_bridged", "max"),
                d_gap_matched=("d_gap_matched", "mean")).reset_index()
            f.write("## Ours − 其他模型（同 seed 配對，再對 seed 平均）\n\n" + ac.md_table(pm) + "\n")
    log(f"summary written to {args.out}/summary.md")
    log("\n" + ac.md_table(by_model[by_model.subset == "全部"][
        ["model", "epochs", "gap", "n_seeds", "n", "clean_bridged", "gap_bridged", "kept_bridged", "gap_matched"]]))


# ---- 主程式
if not args.summarize_only:
    tj, tdir, _ = fb.find_data(args.data_root)
    coco, obs = fb.load_index(tj, tdir)
    order, st = dm.detect_spine_order(coco)
    index = ac.filament_index(coco, order)
    _, va = fb.split(obs, args.fold, args.n_folds)
    if args.limit:
        va = va[:args.limit]
    t0 = time.time()
    targets = select_targets(obs, va, index)
    if args.only:                                        # 只留指定的細絲（塗法與完整測試完全相同）
        keep = set(args.only.split(","))
        targets = {o: [t for t in ts if f"{o}:{t['ann_id']}" in keep] for o, ts in targets.items()}
        targets = {o: ts for o, ts in targets.items() if ts}
        args.n_figures = max(args.n_figures, sum(map(len, targets.values())))
        log(f"--only: {sum(map(len, targets.values()))}/{len(keep)} requested filaments found")
    n_t = sum(map(len, targets.values()))
    log(f"spine order {order} | {n_t} target filaments in {len(targets)}/{len(va)} images "
        f"(length ≥ {max(GAPS) + 2 * args.margin}px, ≤{args.per_image}/image) | {time.time() - t0:.0f}s")
    pd.DataFrame([{k: t[k] for k in ("observation", "annotator", "ann_id", "length", "axis_dev", "diag_frac")}
                  for ts in targets.values() for t in ts]).to_csv(os.path.join(args.out, "targets.csv"), index=False)

    def unions(o):
        """所有標註者的細絲聯集：稍微放大（決定要塗的像素）與放大更多（取背景時避開細絲）"""
        u = obs[o]["union"]
        u = mu.decode(u).astype(np.uint8) if u is not None else np.zeros((fb.SIZE, fb.SIZE), np.uint8)
        return (cv2.dilate(u, np.ones((7, 7), np.uint8)) > 0,
                cv2.dilate(u, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0)

    if args.preview:                                     # 只看塗出來的斷口，不跑模型
        pdir = os.path.join(args.out, "preview")
        os.makedirs(pdir, exist_ok=True)
        n = 0
        for o, ts in targets.items():
            gray = fb.read_gray(obs[o]["path"])
            ud, uf = unions(o)
            imgs = {g: paint(gray, ts, g, ud, uf)[0] for g in GAPS}
            for t in ts:
                save_panel(os.path.join(pdir, f"{o}_{t['ann_id']}.png"),
                           [crop_rgb(gray, t)] + [crop_rgb(imgs[g], t) for g in GAPS],
                           ["original"] + [f"gap {g}px" for g in GAPS])
                n += 1
                if n >= args.preview:
                    break
            if n >= args.preview:
                break
        fb_n = sum(1 for ts in targets.values() for t in ts if None in t.get("fill_src", {}).values())
        log(f"saved {n} previews in {pdir} | 找不到可複製的背景、改用平滑雜訊的細絲：{fb_n}")
    else:
        for r in args.runs:
            run_one(r, obs, targets, unions)
        summarize()
else:
    summarize()
