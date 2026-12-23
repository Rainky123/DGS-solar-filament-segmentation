# Spine-Supervised Direction-Guided Scanning for Instance Segmentation of Solar Filaments

MIS583 深度學習 期末專題 第 11 組（Group 11）

林書瑀 M154020008、陳俞妏 M154020020

## 問題

太陽細絲在影像中常常中間變淡，一般的分割模型容易把一條細絲切成好幾段，或只留下碎片。

## 方法

我們在 U-Net 上加了兩個部分：

1. 方向頭：從解碼器 1/4 解析度的特徵預測每個位置的細絲方向，並給一個信心值 c。訓練時用標註的骨架（spine）來監督方向。
2. DGS：每個位置沿著預測的方向往前、往後各走 K 步，把沿路的特徵整理起來，再加回原本的特徵。
   這樣斷口處也能拿到兩端的資訊。

```
F' = F + c · W · Δ
```

Δ 是沿路徑整理出的特徵，W 初始化為 0，所以剛開始訓練時模型和原本的 U-Net 完全一樣。

### 比較的版本

為了確認效果真的來自「方向」，我們固定其他設定，只換 DGS 走的方向，比較六種版本：

| 版本 | DGS 沿哪個方向讀特徵 |
|---|---|
| Baseline | 不使用 DGS |
| Learned | 沒有方向監督，路徑由分割 loss 自己學 |
| Gradient | 影像梯度算出的方向 |
| Fixed | 固定水平 + 垂直 |
| **Ours** | 方向頭預測的方向（骨架監督） |
| Oracle | 骨架上直接用正確方向（上限參考） |

## 資料

使用 Kaggle 比賽 [filament-segmentation-2026](https://www.kaggle.com/competitions/filament-segmentation-2026) 的 MAGFiLO 1.0 資料。
訓練集有 707 張 2048×2048 的影像，標註為 COCO 格式，每條細絲有多邊形和骨架折線，部分影像有多位標註者。

測試集答案沒有公開，所以我們把 707 張依觀測名稱分成 3 個 fold，使用 fold 0（訓練 489 張、驗證 218 張）。
資料與模型權重檔案太大，沒有放在這個 repo。

## 結果

fold 0 驗證集，3 個 seed 的平均。門檻與最小面積在驗證集上選擇，所有模型用同一套規則。

| 模型 | PQ | Dice | 碎片 | 切斷 |
|---|---|---|---|---|
| Baseline | 0.393 | 0.687 | 371 | 144 |
| Learned | 0.392 | 0.687 | 397 | 154 |
| Gradient | 0.399 | 0.692 | 374 | 144 |
| Fixed | 0.408 | 0.694 | 340 | 132 |
| **Ours** | **0.411** | **0.694** | **310** | **119** |
| Oracle | 0.416 | 0.694 | 238 | 93 |

- Ours 的 PQ 比 Baseline 高約 0.018，碎片和切斷都減少約 16~17%。
- 2×2 對照：只加方向監督（Head-only）PQ 0.403，只加 DGS 不監督方向（No-dir）0.397，兩者一起（Ours）0.411 最好。
- Fixed 已經拿到大部分的 PQ 進步，但碎片和切斷從 Fixed、Ours 到 Oracle 一路減少。
- K = 8 / 16 / 32 的 PQ 分別是 0.409 / 0.411 / 0.407，差異不大。

### 人工斷口測試

把驗證集細絲中間的一段換成背景，看模型能不能把兩側接成同一條。
斷口 32 px 時，Baseline 接起來的比例是 0.342，Ours 是 0.516。
斷口內 Ours 的平均信心約 0.93，Gradient 只有 0.40（和背景差不多），所以 Gradient 在斷口處幫助不大。

![gap examples](gap_examples.png)

完整內容請見 [final_report.pdf](final_report.pdf)。

## 檔案

```
filament_baseline.py         資料讀取、前處理、U-Net、PQ / Dice
dgs_model.py                 方向標籤、方向頭、DGS、loss
analysis_common.py           08、09 共用
01_prepare_data.py           檢查資料、切 fold、建快取
02_train_baseline.py         訓練 baseline
03_eval_baseline.py          評估 baseline
05_build_direction_cache.py  骨架 -> 方向標籤
06_train_dgs.py              訓練 DGS 各版本
07_eval_dgs.py               評估 DGS
08_filament_analysis.py      依角度、長度分組分析
09_gap_test.py               人工斷口測試
test_dgs.py                  單元測試
run_fold0.sh                 完整流程範例
gap_examples.png             人工斷口測試範例圖
final_report.pdf             期末報告
```

## 執行

```bash
pip install -r requirements.txt

python 01_prepare_data.py --data_root DATA --cache_dir CACHE
python 05_build_direction_cache.py --data_root DATA --cache_dir CACHE --dir_dir DIRS
python test_dgs.py

python 02_train_baseline.py --data_root DATA --cache_dir CACHE --fold 0 --epochs 80 --gpu 0
python 06_train_dgs.py --data_root DATA --cache_dir CACHE --dir_dir DIRS --path ours --fold 0 --epochs 80 --gpu 0

python 03_eval_baseline.py --data_root DATA --run_dir runs/A_unet_resnet34_ep80_fold0 --gpu 0
python 07_eval_dgs.py --data_root DATA --dir_dir DIRS --run_dir runs/DGS_ours_K16_ep80_fold0_s0 --gpu 0
```

`--path` 可以換成 `learned`、`gradient`、`fixed`、`oracle_dir`。
我們用一張 GTX 1080 Ti，每個 seed 訓練約 3 小時，評估約 20 分鐘。

## 參考

- MAGFiLO dataset / Kaggle filament-segmentation-2026
- segmentation_models_pytorch
