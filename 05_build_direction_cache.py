"""把骨架標註轉成方向標籤 t=(cos2θ, sin2θ)，存成 1/4 解析度（只要跑一次）。

    python 05_build_direction_cache.py --data_root DATA --cache_dir CACHE --dir_dir DIRS

每張存成 float16 (4, 512, 512)：[u, v, 骨架遮罩, 背景遮罩]。
另外會在 splits/direction_check/ 存幾張檢查圖。
"""
import argparse
import json
import os

import cv2
import numpy as np

import dgs_model as dm
import filament_baseline as fb

ap = argparse.ArgumentParser()
ap.add_argument("--data_root", required=True)
ap.add_argument("--cache_dir", required=True, help="the cache built by 01_prepare_data.py (needs meta.json)")
ap.add_argument("--dir_dir", required=True, help="where to store the direction maps (~1.4 GB for 707 images)")
ap.add_argument("--order", choices=["auto", "xy", "yx"], default="auto")
ap.add_argument("--n_figures", type=int, default=8)
args = ap.parse_args()

# ---- 讀資料、確認快取
tj, tdir, _ = fb.find_data(args.data_root)
coco, obs = fb.load_index(tj, tdir)
ids = list(obs)
fb.build_cache(obs, ids, args.cache_dir)                 # 已快取的會跳過；確保 meta.json 有所有影像

# ---- 1. 骨架座標順序
order, stats = dm.detect_spine_order(coco)
print(f"spine points inside their polygon: xy {stats['xy']:.1%} | yx {stats['yx']:.1%} -> detected '{order}'")
if args.order != "auto":
    print(f"using --order {args.order} as requested")
    order = args.order
n_sp = sum(1 for a in coco["annotations"] if a.get("spine"))
print(f"filaments with a spine: {n_sp} / {len(coco['annotations'])}")

# ---- 2. 方向標籤
dm.build_direction_cache(coco, obs, ids, args.cache_dir, args.dir_dir, order)

# 統計：骨架格子數、標註者不一致（t 變短）的比例
cov, short = [], []
for o in ids:
    d = np.load(os.path.join(args.dir_dir, o + ".npy")).astype(np.float32)
    sp = d[2] > 0.5
    cov.append(sp.mean())
    if sp.any():
        short.append((np.hypot(d[0], d[1])[sp] < 0.7).mean())
info = dict(order=order, inside_fraction=stats, n_images=len(ids), n_with_spine=n_sp,
            spine_cell_fraction=float(np.mean(cov)), short_t_fraction=float(np.mean(short)) if short else None)
json.dump(info, open(os.path.join(args.dir_dir, "info.json"), "w"), indent=1)
print(f"spine cells per image: {info['spine_cell_fraction']:.2%} of the 512x512 grid | "
      f"cells where annotators disagree (|t| < 0.7): {info['short_t_fraction']:.1%}")

# ---- 3. 檢查圖
fig_dir = os.path.join("splits", "direction_check")
os.makedirs(fig_dir, exist_ok=True)
multi = [o for o in ids if len(obs[o]["annotators"]) > 1]          # 優先挑多人標註的影像
pick = (multi + [o for o in ids if o not in multi])[:args.n_figures]
sp_index = dm.spines_index(coco)
for o in pick:
    g = cv2.resize(fb.read_gray(obs[o]["path"]), (dm.G, dm.G), interpolation=cv2.INTER_AREA)
    d = np.load(os.path.join(args.dir_dir, o + ".npy")).astype(np.float32)
    ang = (np.degrees(np.arctan2(d[1], d[0])) % 360) / 2                     # 2θ -> θ（0–180 度）-> OpenCV 色相
    hsv = np.stack([ang.astype(np.uint8), np.full_like(g, 255),
                    (np.clip(np.hypot(d[0], d[1]), 0, 1) * 255).astype(np.uint8)], -1)
    dir_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    dir_rgb[d[2] < 0.5] = (cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)[d[2] < 0.5] * 0.4).astype(np.uint8)
    over = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    colors = [(0, 255, 255), (255, 0, 255), (255, 255, 0)]
    for ai, a in enumerate(obs[o]["annotators"]):
        for spl in sp_index.get(a, []):
            p = np.round(dm.spine_points(spl, order) / dm.GRID).astype(np.int32)
            cv2.polylines(over, [p], False, colors[ai % 3], 1)
    cv2.imwrite(os.path.join(fig_dir, f"{o}.png"),
                np.concatenate([cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), dir_rgb, over], 1))
print(f"saved {len(pick)} figures in {fig_dir} (image | direction map | spines, one colour per annotator)")
print("done. next: python 06_train_dgs.py --data_root", args.data_root, "--cache_dir", args.cache_dir,
      "--dir_dir", args.dir_dir, "--path ours --fold 0 --gpu 0")
