"""依細絲的角度與長度分組，比較各模型的命中率與被切斷率。

    python 08_filament_analysis.py --data_root DATA --dir_dir DIRS --gpu 0 --runs RUN1 RUN2 ...
    python 08_filament_analysis.py --summarize_only

每個 run 要先跑過 03 或 07，才會知道它用的門檻。結果存在 analysis/filaments/。
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

import analysis_common as ac
import dgs_model as dm
import filament_baseline as fb

ap = argparse.ArgumentParser()
ap.add_argument("--data_root")
ap.add_argument("--runs", nargs="*", default=[])
ap.add_argument("--dir_dir", default=None, help="方向圖（只有 oracle 版本推論時需要）")
ap.add_argument("--ckpt", default="best.pt")
ap.add_argument("--out", default="analysis/filaments")
ap.add_argument("--no_tta", action="store_true")
ap.add_argument("--save_probs", action="store_true", help="把推論的機率圖存成 <run>/eval_best/val_probs.npz")
ap.add_argument("--limit", type=int, default=0, help="只分析前 N 張驗證影像（測試用）")
ap.add_argument("--summarize_only", action="store_true")
ap.add_argument("--gpu", type=int, default=0)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
log = fb.make_logger(os.path.join(args.out, "log.txt"))

ANGLE_BINS = [(0, 15, "0-15°（接近水平/垂直）"), (15, 30, "15-30°"), (30, 45.01, "30-45°（斜向）")]


# ---- 1–2. 每個 run：推論、每條細絲的特徵與配對
def analyze_run(run_dir, coco, obs, index):
    name = os.path.basename(os.path.normpath(run_dir))
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    model_name, seed, epochs = ac.run_label(cfg)
    thr, ma = ac.best_setting(run_dir, args.ckpt)
    _, va = fb.split(obs, cfg.get("fold", 0), cfg.get("n_folds", 3))
    if args.limit:
        va = va[:args.limit]
    saved = ac.load_saved_probs(run_dir, args.ckpt)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    model = kind = None
    to_save, rows, t0 = {}, [], time.time()
    log(f"== {name} | model {model_name} seed {seed} ep {epochs} | thr {thr} min_area {ma} | "
        f"{len(va)} images | {'saved probs' if saved is not None else 'inference'}")
    for k, o in enumerate(va):
        if saved is not None and o in saved.files:
            p = saved[o]
        else:
            if model is None:
                model, _, kind = ac.load_run(run_dir, args.ckpt, device)
            p = ac.predict_u8(model, kind, fb.read_gray(obs[o]["path"]), device, not args.no_tta,
                              ac.oracle_field(cfg, args.dir_dir, o))
        if args.save_probs:
            to_save[o] = p
        pred = fb.instances(p.astype(np.float32) / 255, thr, ma)
        for iid in obs[o]["annotators"]:
            fl = index.get(iid, [])
            if not fl:
                continue
            best, status, ntouch = ac.match_filaments([f["rle"] for f in fl], pred)
            for f, b, s, nt in zip(fl, best, status, ntouch):
                feat = ac.spine_features(f["spine"]) or dict(length=np.nan, theta=np.nan, axis_dev=np.nan,
                                                             diag_frac=np.nan, straightness=np.nan)
                rows.append(dict(run=name, model=model_name, seed=seed, epochs=epochs, observation=o,
                                 annotator=iid, ann_id=f["id"], status=s, best_iou=round(float(b), 4),
                                 n_touch=int(nt), **{kk: round(v, 3) for kk, v in feat.items()}))
        if (k + 1) % 50 == 0:
            log(f"  {k + 1}/{len(va)} images ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, f"{name}_filaments.csv"), index=False)
    if args.save_probs and saved is None:
        d = os.path.join(run_dir, "eval_" + os.path.splitext(args.ckpt)[0])
        np.savez_compressed(os.path.join(d, "val_probs.npz"), **to_save)
        log(f"  saved probabilities to {d}/val_probs.npz")
    # 檢查：命中數要等於正式評估的 TP（只在分析整個驗證集時比對）
    tp = int((df.status == "tp").sum())
    if not args.limit:
        ref = json.load(open(os.path.join(run_dir, "eval_" + os.path.splitext(args.ckpt)[0],
                                          "val_metrics.json")))["best_by_pq"]["tp"]
        log(f"  check: TP here {tp} vs official {int(ref)} -> {'OK' if tp == int(ref) else 'MISMATCH'}")
    log(f"  {len(df)} filaments, recall {tp / max(len(df), 1):.4f} ({time.time() - t0:.0f}s)")


# ---- 3. 分組彙整
def group_stats(df, col, bins):
    out = []
    for lo, hi, lab in bins:
        g = df[(df[col] >= lo) & (df[col] < hi)]
        if len(g):
            out.append(dict(group=col, bin=lab, n=len(g), recall=(g.status == "tp").mean(),
                            split=(g.status == "split").mean(), partial=(g.status == "partial").mean(),
                            missed=(g.status == "missed").mean(), mean_iou=g.best_iou.mean()))
    return out


def summarize():
    df = ac.read_run_tables(args.out, "filaments")
    if df.empty:
        log("no *_filaments.csv found")
        return
    # 長度分三等份：邊界由正確細絲本身決定（每個 run 的細絲相同，取第一個 run 的即可）
    ref = df[df.run == df.run.iloc[0]].length.dropna()
    q1, q2 = np.quantile(ref, [1 / 3, 2 / 3])
    len_bins = [(0, q1, f"短（<{q1:.0f}px）"), (q1, q2, f"中（{q1:.0f}–{q2:.0f}px）"), (q2, 1e9, f"長（>{q2:.0f}px）")]
    rows = []
    for (run, model, seed, epochs), g in df.groupby(["run", "model", "seed", "epochs"]):
        base = dict(run=run, model=model, seed=seed, epochs=epochs)
        rows += [dict(base, **r) for r in group_stats(g, "axis_dev", [(0, 1e9, "全部")])]
        rows += [dict(base, **r) for r in group_stats(g, "axis_dev", ANGLE_BINS)]
        rows += [dict(base, **r) for r in group_stats(g, "length", len_bins)]
    by_run = pd.DataFrame(rows)
    by_run.loc[by_run.bin == "全部", "group"] = "all"
    by_run.to_csv(os.path.join(args.out, "summary_by_run.csv"), index=False)

    keys = ["model", "epochs", "group", "bin"]
    by_model = by_run.groupby(keys, sort=False).agg(
        n_seeds=("seed", "nunique"), n=("n", "mean"), recall=("recall", "mean"), recall_min=("recall", "min"),
        recall_max=("recall", "max"), split=("split", "mean"), partial=("partial", "mean"),
        missed=("missed", "mean"), mean_iou=("mean_iou", "mean")).reset_index()
    by_model.to_csv(os.path.join(args.out, "summary_by_model.csv"), index=False)

    # 同 seed、同 epoch 配對：Ours − 其他模型
    ours = by_run[by_run.model == "ours"].set_index(["seed", "epochs", "group", "bin"])
    pr = []
    for _, r in by_run[by_run.model != "ours"].iterrows():
        key = (r.seed, r.epochs, r.group, r.bin)
        if key in ours.index:
            o = ours.loc[key]
            pr.append(dict(vs=r.model, seed=r.seed, epochs=r.epochs, group=r.group, bin=r.bin, n=r.n,
                           d_recall=o.recall - r.recall, d_split=o.split - r.split))
    paired = pd.DataFrame(pr)
    if len(paired):
        paired.to_csv(os.path.join(args.out, "paired_vs_ours.csv"), index=False)

    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("# 依細絲方向與長度分組（命中率=IoU>0.5 的細絲比例）\n\n")
        f.write("## 各模型（seed 平均）\n\n" + ac.md_table(by_model) + "\n\n")
        if len(paired):
            pm = paired.groupby(["vs", "epochs", "group", "bin"], sort=False).agg(
                n_seeds=("seed", "nunique"), d_recall=("d_recall", "mean"), d_recall_min=("d_recall", "min"),
                d_recall_max=("d_recall", "max"), d_split=("d_split", "mean")).reset_index()
            f.write("## Ours − 其他模型（同 seed 配對，再對 seed 平均）\n\n" + ac.md_table(pm) + "\n")
    log(f"summary written to {args.out}/summary.md")
    log("\n" + ac.md_table(by_model[["model", "epochs", "group", "bin", "n_seeds", "n", "recall", "split"]]))


if not args.summarize_only:
    tj, tdir, _ = fb.find_data(args.data_root)
    coco, obs = fb.load_index(tj, tdir)
    order, st = dm.detect_spine_order(coco)
    log(f"spine order {order} {st}")
    index = ac.filament_index(coco, order)
    for r in args.runs:
        analyze_run(r, coco, obs, index)
summarize()
