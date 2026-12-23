"""檢查資料、切 fold、建立訓練快取（只要跑一次）。

    python 01_prepare_data.py --data_root DATA --cache_dir CACHE
"""
import argparse
import contextlib
import io
import json
import os

import filament_baseline as fb   # 共用模組（同一個資料夾）

# ---- 命令列參數
ap = argparse.ArgumentParser()
ap.add_argument("--data_root", required=True, help="folder that contains the unzipped Kaggle data")
ap.add_argument("--cache_dir", required=True, help="local disk folder for the .npy cache (~9 GB for all 707 images)")
ap.add_argument("--n_folds", type=int, default=3)
ap.add_argument("--only_fold", type=int, default=None,
                help="cache only the training images of this fold (saves disk); default caches all images")
args = ap.parse_args()

# ---- 找資料、讀標註
os.makedirs("splits", exist_ok=True)
tj, tdir, test_dir = fb.find_data(args.data_root)
print("train json :", tj)
print("train image:", tdir)
print("test images:", test_dir)
coco, obs = fb.load_index(tj, tdir)

# ---- 統計、fold 切分、人類參考值
# 把這段印出的內容同時存成 splits/data_summary.txt
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    fb.describe(coco, obs)
    for k in range(args.n_folds):
        tr, va = fb.split(obs, k, args.n_folds)
        print(f"fold {k}: train {len(tr)} / val {len(va)} observations")
        json.dump(dict(fold=k, n_folds=args.n_folds, train=tr, val=va),
                  open(f"splits/fold{k}_of{args.n_folds}.json", "w"), indent=0)
    h = fb.inter_annotator_pq(obs)                      # 標註者 B 對 A 的 PQ（人類一致程度）
    if h:
        print(f"human reference (annotator B vs A, {h['n_images']} images): "
              f"PQ {h['pq']:.4f}  SQ {h['sq']:.4f}  RQ {h['rq']:.4f}")
print(buf.getvalue())
open("splits/data_summary.txt", "w", encoding="utf-8").write(buf.getvalue())

# ---- 建立快取
# 預設快取全部影像，之後換 fold 不用重做；--only_fold 只快取該 fold 的訓練影像
ids = fb.split(obs, args.only_fold, args.n_folds)[0] if args.only_fold is not None else list(obs)
fb.build_cache(obs, ids, args.cache_dir)
print("done. next: python 02_train_baseline.py --data_root", args.data_root, "--cache_dir", args.cache_dir)
