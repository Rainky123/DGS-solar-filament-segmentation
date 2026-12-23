"""訓練 baseline：U-Net + ResNet-34。

    python 02_train_baseline.py --data_root DATA --cache_dir CACHE --fold 0 --gpu 0

結果存在 runs/<run 名稱>/，best.pt 依驗證集 PQ 挑選。
正式數字請用 03_eval_baseline.py 重新評估。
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

import filament_baseline as fb

# ---- 命令列參數
ap = argparse.ArgumentParser()
ap.add_argument("--data_root", required=True)
ap.add_argument("--cache_dir", required=True)
ap.add_argument("--run_name", default=None, help="default: A_unet_<encoder>_ep<epochs>_fold<k>")
ap.add_argument("--runs_dir", default="runs")
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--n_folds", type=int, default=3)
ap.add_argument("--encoder", default="resnet34")
ap.add_argument("--no_pretrained", action="store_true", help="do not load ImageNet weights (offline server)")
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--crop", type=int, default=512)
ap.add_argument("--per_image", type=int, default=4, help="random crops per training image per epoch")
ap.add_argument("--batch_size", type=int, default=8)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--eval_every", type=int, default=5)
ap.add_argument("--eval_limit", type=int, default=40, help="val images used during training (0 = all)")
ap.add_argument("--thr", type=float, default=0.5, help="probability threshold used during training eval")
ap.add_argument("--min_area", type=int, default=100)
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--resume", action="store_true", help="continue from runs/<run_name>/checkpoint.pt")
ap.add_argument("--smoke", action="store_true", help="tiny run (20 train / 8 val images, 1 epoch) to test the setup")
ap.add_argument("--overwrite", action="store_true", help="allow writing into a run dir that already has weights")
args = ap.parse_args()

# ---- 輸出資料夾與 log
if args.smoke:                                          # 試跑：1 epoch、驗證 8 張
    args.epochs, args.eval_every, args.eval_limit = 1, 1, 8
run = args.run_name or f"A_unet_{args.encoder}_ep{args.epochs}_fold{args.fold}" + ("_smoke" if args.smoke else "")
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

# 把這個資料夾裡的程式複製一份到 runs/<run>/code/（研究紀錄規則：每次執行都留下程式）
code_dir = os.path.join(out, "code")
os.makedirs(code_dir, exist_ok=True)
here = os.path.dirname(os.path.abspath(__file__))
for f in os.listdir(here):
    if f.endswith((".py", ".sh", ".txt", ".md")):
        shutil.copy2(os.path.join(here, f), code_dir)

# 記錄參數與執行環境
device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
env = dict(host=socket.gethostname(), python=platform.python_version(), torch=torch.__version__,
           cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
           start=time.strftime("%Y-%m-%d %H:%M:%S"), command=" ".join(sys.argv))
json.dump(dict(vars(args), run_name=run, env=env), open(os.path.join(out, "config.json"), "w"), indent=1)
log(f"run {run} -> {out}")
log("env:", env)

# ---- 資料與 fold 切分
tj, tdir, _ = fb.find_data(args.data_root)
coco, obs = fb.load_index(tj, tdir)
tr, va = fb.split(obs, args.fold, args.n_folds)
os.makedirs("splits", exist_ok=True)
json.dump(dict(fold=args.fold, n_folds=args.n_folds, train=tr, val=va),
          open(f"splits/fold{args.fold}_of{args.n_folds}.json", "w"), indent=0)
if args.smoke:
    tr, va = tr[:20], va[:8]
log(f"fold {args.fold}/{args.n_folds}: train {len(tr)} / val {len(va)} observations")

# ---- 訓練
fb.build_cache(obs, tr, args.cache_dir, log=log)          # 已快取的影像會直接跳過
model, hist = fb.train(
    obs, tr, va, out, encoder=args.encoder, pretrained=not args.no_pretrained, epochs=args.epochs,
    crop=args.crop, per_image=args.per_image, batch_size=args.batch_size, lr=args.lr,
    workers=args.workers, seed=args.seed, eval_every=args.eval_every,
    eval_limit=args.eval_limit or None, thr=args.thr, min_area=args.min_area,
    cache_dir=args.cache_dir, log=log, device=device, resume=args.resume)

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
        f"Dice {b['val_dice']:.4f} | Dice/img {b['val_dice_img']:.4f} | Dice/annotator {b['val_dice_ann']:.4f}")
log(f"done. next: python 03_eval_baseline.py --data_root {args.data_root} --run_dir {out} --gpu {args.gpu}")
