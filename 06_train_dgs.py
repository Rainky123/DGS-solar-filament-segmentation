"""訓練 U-Net + 方向頭 + DGS。

    python 06_train_dgs.py --data_root DATA --cache_dir CACHE --dir_dir DIRS --path ours --fold 0 --gpu 0

--path 決定 DGS 沿哪個方向讀特徵：
    ours        方向頭預測的方向（有骨架監督）
    learned     沒有方向監督，路徑座標可以回傳梯度
    gradient    影像梯度（結構張量）
    fixed       固定水平 + 垂直
    oracle_dir  骨架上用正確方向，信心仍用預測值（上限參考）
Baseline 請用 02_train_baseline.py。
"""
import argparse
import json
import os
import platform
import shutil
import socket
import sys
import time

import torch

import dgs_model as dm
import filament_baseline as fb

# ---- 命令列參數
ap = argparse.ArgumentParser()
ap.add_argument("--data_root", required=True)
ap.add_argument("--cache_dir", required=True)
ap.add_argument("--dir_dir", required=True)
ap.add_argument("--path", choices=dm.PATHS, default="ours")
ap.add_argument("--K", type=int, default=16, help="steps forward and backward")
ap.add_argument("--h", type=float, default=1.0, help="step length in 1/4-resolution cells (1 cell = 4 px)")
ap.add_argument("--mid", type=int, default=32, help="channels inside DGS")
ap.add_argument("--pool", choices=dm.POOLS, default="mean",
                help="how DGS summarises the path samples: mean (original) or attn (learned weights)")
ap.add_argument("--lam_d", type=float, default=1.0)
ap.add_argument("--lam_b", type=float, default=0.1)
ap.add_argument("--run_name", default=None, help="default: DGS_<path>_K<K>_ep<epochs>_fold<k>_s<seed>")
ap.add_argument("--runs_dir", default="runs")
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--n_folds", type=int, default=3)
ap.add_argument("--encoder", default="resnet34")
ap.add_argument("--no_pretrained", action="store_true")
ap.add_argument("--init", default=None, help="start the U-Net from a baseline best.pt")
ap.add_argument("--freeze", default="", help="comma list of encoder,decoder,segmentation_head to freeze")
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--crop", type=int, default=512)
ap.add_argument("--per_image", type=int, default=4)
ap.add_argument("--batch_size", type=int, default=8)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--eval_every", type=int, default=5)
ap.add_argument("--eval_limit", type=int, default=40)
ap.add_argument("--thr", type=float, default=0.5)
ap.add_argument("--min_area", type=int, default=100)
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--resume", action="store_true")
ap.add_argument("--allow_cpu", action="store_true", help="allow training on CPU when no GPU is available")
ap.add_argument("--smoke", action="store_true", help="tiny run (20 train / 8 val images, 1 epoch)")
ap.add_argument("--overwrite", action="store_true", help="allow writing into a run dir that already has weights")
args = ap.parse_args()

# ---- 輸出資料夾、log、程式快照
if args.smoke:
    args.epochs, args.eval_every, args.eval_limit = 1, 1, 8
pool_tag = "" if args.pool == "mean" else f"_{args.pool}"      # 原版（mean）的 run 名稱維持不變
run = args.run_name or (f"DGS_{args.path}{pool_tag}_K{args.K}_ep{args.epochs}_fold{args.fold}_s{args.seed}"
                        + ("_smoke" if args.smoke else ""))
out = os.path.join(args.runs_dir, run)
# 防止覆蓋舊結果：資料夾裡已有訓練好的權重，又沒有 --resume / --overwrite 就停下來
if not args.resume and not args.overwrite and any(
        os.path.exists(os.path.join(out, f)) for f in ("best.pt", "last.pt", "checkpoint.pt")):
    raise SystemExit(f"[停止] {out} 已經有訓練結果，為避免覆蓋：\n"
                     f"  換一個名字：--run_name <新名稱>\n"
                     f"  接著上次繼續：--resume\n"
                     f"  確定要覆蓋：--overwrite")
os.makedirs(out, exist_ok=True)
log = fb.make_logger(os.path.join(out, "train_log.txt"))
code_dir = os.path.join(out, "code")
os.makedirs(code_dir, exist_ok=True)
here = os.path.dirname(os.path.abspath(__file__))
for f in os.listdir(here):
    if f.endswith((".py", ".sh", ".txt", ".md")):
        shutil.copy2(os.path.join(here, f), code_dir)

if not torch.cuda.is_available() and not args.allow_cpu:   # 避免拿不到 GPU 時默默改用 CPU（慢 7 倍）
    raise SystemExit("[停止] 找不到可用的 GPU（torch.cuda.is_available() = False）。"
                     "確認 nvidia-smi／驅動正常後再跑；真的要用 CPU 請加 --allow_cpu")
device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
env = dict(host=socket.gethostname(), python=platform.python_version(), torch=torch.__version__,
           cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
           start=time.strftime("%Y-%m-%d %H:%M:%S"), command=" ".join(sys.argv))
json.dump(dict(vars(args), run_name=run, env=env), open(os.path.join(out, "config.json"), "w"), indent=1)
log(f"run {run} -> {out}")
log("env:", env)

# ---- 資料與 fold（和 baseline 同一套切分）
tj, tdir, _ = fb.find_data(args.data_root)
coco, obs = fb.load_index(tj, tdir)
tr, va = fb.split(obs, args.fold, args.n_folds)
if args.smoke:
    tr, va = tr[:20], va[:8]
log(f"fold {args.fold}/{args.n_folds}: train {len(tr)} / val {len(va)} observations")
missing = [o for o in tr + va if not os.path.exists(os.path.join(args.dir_dir, o + ".npy"))]
if missing:
    raise SystemExit(f"{len(missing)} direction maps missing in {args.dir_dir}: run 05_build_direction_cache.py first")

# ---- 訓練
model, hist = dm.train_spinelink(
    obs, tr, va, out, args.cache_dir, args.dir_dir, path=args.path, encoder=args.encoder,
    pretrained=not args.no_pretrained, K=args.K, h=args.h, mid=args.mid, lam_d=args.lam_d, lam_b=args.lam_b,
    epochs=args.epochs, crop=args.crop, per_image=args.per_image, batch_size=args.batch_size, lr=args.lr,
    workers=args.workers, seed=args.seed, eval_every=args.eval_every, eval_limit=args.eval_limit or None,
    thr=args.thr, min_area=args.min_area, log=log, device=device, resume=args.resume, init=args.init,
    freeze=[p for p in args.freeze.split(",") if p], pool=args.pool)

# ---- 整理結果
try:
    import pandas as pd
    pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
except ImportError:
    pass
ev = [h for h in hist if "val_pq" in h]
if ev:
    b = max(ev, key=lambda h: h["val_pq"])
    log(f"best epoch {b['epoch']}: val PQ {b['val_pq']:.4f} | SQ {b['val_sq']:.4f} | RQ {b['val_rq']:.4f} | "
        f"Dice {b['val_dice']:.4f} | orient_err {b['orient_err']:.1f} deg")
log(f"done. next: python 07_eval_dgs.py --data_root {args.data_root} --dir_dir {args.dir_dir} --run_dir {out} --gpu {args.gpu}")
