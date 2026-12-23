#!/bin/bash
# fold 0 完整流程。先把下面三個路徑改成自己的。
# 用法: bash run_fold0.sh
D=/path/to/filament            # Kaggle 資料解壓的位置
C=/path/to/filament_cache      # 01 產生的快取
R=/path/to/filament_dir        # 05 產生的方向標籤
EP=80

python 01_prepare_data.py --data_root $D --cache_dir $C
python 05_build_direction_cache.py --data_root $D --cache_dir $C --dir_dir $R
python test_dgs.py

for s in 0 1 2; do
  python 02_train_baseline.py --data_root $D --cache_dir $C --fold 0 --gpu 0 --epochs $EP --seed $s \
    --run_name A_unet_resnet34_ep${EP}_fold0_s$s
  for p in ours learned gradient fixed oracle_dir; do
    python 06_train_dgs.py --data_root $D --cache_dir $C --dir_dir $R --path $p --fold 0 --gpu 0 --epochs $EP --seed $s
  done
done

# 評估（run 名稱依 02 / 06 實際產生的資料夾為準）
for run in runs/*; do
  case $run in
    runs/A_*)   python 03_eval_baseline.py --data_root $D --run_dir $run --gpu 0 ;;
    runs/DGS_*) python 07_eval_dgs.py --data_root $D --dir_dir $R --run_dir $run --gpu 0 ;;
  esac
done

# 分析
python 08_filament_analysis.py --data_root $D --dir_dir $R --gpu 0 --runs runs/*
python 09_gap_test.py --data_root $D --dir_dir $R --gpu 0 --runs runs/*
