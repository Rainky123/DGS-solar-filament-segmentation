"""在完整驗證集上評估 DGS 模型，流程與輸出格式和 03_eval_baseline.py 相同。

    python 07_eval_dgs.py --data_root DATA --dir_dir DIRS --run_dir runs/DGS_ours_K16_fold0_s0 --gpu 0
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

import dgs_model as dm
import filament_baseline as fb

# ---- 命令列參數
ap = argparse.ArgumentParser()
ap.add_argument("--data_root", required=True)
ap.add_argument("--run_dir", required=True)
ap.add_argument("--dir_dir", required=True, help="direction maps (only used by the oracle variant)")
ap.add_argument("--ckpt", default="best.pt", help="best.pt or last.pt inside run_dir")
ap.add_argument("--fold", type=int, default=None, help="default: read from run_dir/config.json")
ap.add_argument("--n_folds", type=int, default=None)
ap.add_argument("--thrs", default="0.4,0.5,0.6,0.7")
ap.add_argument("--min_areas", default="100,200,400,800")
ap.add_argument("--no_tta", action="store_true")
ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N val images (0 = all)")
ap.add_argument("--n_figures", type=int, default=6)
ap.add_argument("--save_probs", action="store_true")
ap.add_argument("--gpu", type=int, default=0)
args = ap.parse_args()

# ---- 讀訓練時的設定（fold、編碼器），載入模型
cfg = json.load(open(os.path.join(args.run_dir, "config.json")))
fold = cfg["fold"] if args.fold is None else args.fold
n_folds = cfg["n_folds"] if args.n_folds is None else args.n_folds
out = os.path.join(args.run_dir, "eval_" + os.path.splitext(args.ckpt)[0])
os.makedirs(os.path.join(out, "figures"), exist_ok=True)
log = fb.make_logger(os.path.join(out, "eval_log.txt"))

device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
model, _ = dm.load_spinelink(args.run_dir, args.ckpt, device)          # 依 config.json 重建 SpineLinkNet
tj, tdir, _ = fb.find_data(args.data_root)
coco, obs = fb.load_index(tj, tdir)
_, va = fb.split(obs, fold, n_folds)                    # 和訓練時同一個 fold 的驗證集
if args.limit:
    va = va[:args.limit]
log(f"run {args.run_dir} | path {cfg['path']} K {cfg['K']} | ckpt {args.ckpt} | fold {fold}/{n_folds} | {len(va)} val images | "
    f"TTA {not args.no_tta} | device {device}")

# ---- 1. 推論所有驗證影像
t0 = time.time()
probs = dm.cache_probs(model, obs, va, device, tta=not args.no_tta, dir_dir=args.dir_dir)
log(f"predicted {len(probs)} images in {time.time() - t0:.0f}s")
if args.save_probs:
    np.savez_compressed(os.path.join(out, "val_probs.npz"), **probs)

# ---- 2. 掃描 門檻 × min_area
rows = []
for thr in [float(x) for x in args.thrs.split(",")]:
    for ma in [int(x) for x in args.min_areas.split(",")]:
        r = fb.evaluate_probs(probs, obs, thr, ma)
        r.update(thr=thr, min_area=ma)
        rows.append(r)
        log(f"thr {thr:.2f} min_area {ma:4d} | PQ {r['pq']:.4f} SQ {r['sq']:.4f} RQ {r['rq']:.4f} | "
            f"Dice {r['dice']:.4f} Dice/img {r['dice_img']:.4f} Dice/ann {r['dice_ann']:.4f} | "
            f"TP {r['tp']} FP {r['fp']} FN {r['fn']}")
cols = ["thr", "min_area", "pq", "sq", "rq", "dice", "dice_img", "dice_ann", "tp", "fp", "fn",
        "frag_rate", "merged_preds"]
sweep = pd.DataFrame(rows)[cols].sort_values("pq", ascending=False)
sweep.to_csv(os.path.join(out, "val_sweep.csv"), index=False)
best = sweep.iloc[0].to_dict()                          # PQ 最高的設定
thr, ma = float(best["thr"]), int(best["min_area"])
best_dice = sweep.sort_values("dice", ascending=False).iloc[0]   # 順便記 Dice 最高的設定（兩者常不同）
log(f"BEST by PQ  : thr {thr} min_area {ma} | PQ {best['pq']:.4f} SQ {best['sq']:.4f} RQ {best['rq']:.4f} | "
    f"Dice {best['dice']:.4f} Dice/img {best['dice_img']:.4f} Dice/ann {best['dice_ann']:.4f}")
log(f"best by Dice: thr {best_dice['thr']} min_area {int(best_dice['min_area'])} | "
    f"Dice {best_dice['dice']:.4f} (PQ there {best_dice['pq']:.4f})")

# ---- 3a. 最佳設定下，每張影像的表格
d = fb.evaluate_dice(probs, obs, thr, ma, per_image=True)
per = []
for r in d["per_image"]:
    o = r["observation"]
    pred = fb.instances(probs[o].astype(np.float32) / 255, thr, ma)
    gt = {a: [fb.rle_text(x) for x in rl] for a, rl in obs[o]["annotators"].items()}
    p = fb.evaluate_pq(gt, {o: pred})                   # 這張影像自己的 PQ
    per.append(dict(r, pq=p["pq"], n_pred=len(pred), n_gt=sum(len(v) for v in gt.values()),
                    tp=p["tp"], fp=p["fp"], fn=p["fn"]))
per = pd.DataFrame(per).sort_values("dice")             # 由差到好排序
per.to_csv(os.path.join(out, "val_per_image.csv"), index=False)

# ---- 3b. 錯誤拆解
eb = fb.error_breakdown(probs, obs, thr, ma)
pd.DataFrame(eb["rows"], columns=["type", "cause", "count", "pq_denominator_share"]).to_csv(
    os.path.join(out, "error_breakdown.csv"), index=False)
for t, c, n, s in eb["rows"]:
    log(f"  {t:2s} {c:10s} {n:6d}  {s:6.1%}")

# ---- 3c. 存總結（含人類參考值）
h = fb.inter_annotator_pq(obs, va)
json.dump(dict(run_dir=args.run_dir, ckpt=args.ckpt, path=cfg["path"], K=cfg["K"], fold=fold, n_folds=n_folds, n_val=len(va),
               tta=not args.no_tta, best_by_pq=best,
               best_by_dice=best_dice.to_dict(),
               human_inter_annotator=h, finished=time.strftime("%Y-%m-%d %H:%M:%S")),
          open(os.path.join(out, "val_metrics.json"), "w"), indent=1, default=float)

# ---- 3d. 範例圖：Dice 最差、中間、最好的各幾張
sel = list(per.observation)
pick = sel[:args.n_figures // 3] + sel[len(sel) // 2:len(sel) // 2 + args.n_figures // 3] + \
    sel[len(sel) - (args.n_figures - 2 * (args.n_figures // 3)):]
for o in dict.fromkeys(pick):                           # dict.fromkeys：去重複但保留順序
    u = obs[o]["union"]
    fb.overlay(fb.read_gray(obs[o]["path"]), fb.mu.decode(u) if u is not None else np.zeros((fb.SIZE,) * 2, np.uint8),
               fb.instances(probs[o].astype(np.float32) / 255, thr, ma), os.path.join(out, "figures", f"val_{o}.png"))
log(f"saved results in {out}")
