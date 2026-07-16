# MIRepNet — OpenBCI16 運動想起分類(卒研用セットアップ)

事前学習済みEEG基盤モデル **MIRepNet** を、自前のOpenBCI 16ch脳波データ(左右の運動想起)で
fine-tuning するためのプロジェクト。公式リポジトリ（[staraink/MIRepNet](https://github.com/staraink/MIRepNet)）に、
自分のデータ用の前処理・可視化スクリプトを組み込んだもの。

- 課題: 左右の運動想起(left_hand / right_hand)の2クラス分類
- 機器: OpenBCI Cyton+Daisy（Ultracortex Mark IV, 16ch, 125Hz）
- 現状の結果: val accuracy **89.29%**（被験者1名・40試行・seed 1個, CPU実行）

---

## 1. 環境

| 項目 | 値 |
|---|---|
| OS | Windows 11 |
| Python | 3.13.7（`C:\Users\redjo\AppData\Local\Programs\Python\Python313`） |
| PyTorch | 2.11.0（CPU版, GPUなし） |
| 主要パッケージ | mne, einops, scikit-learn, scipy, pandas, matplotlib |

導入済み。再インストールする場合:

```
pip install mne einops scikit-learn scipy pandas matplotlib
```

> **VS Codeで実行する場合**: 右下のインタプリタが「Python 3.13」になっていることを確認する。
> 別のPython（WindowsAppsのpython3.11など）だと `ModuleNotFoundError: No module named 'torch'` になる。

---

## 2. フォルダ構成

```
MIRepNet/
├── epoch_extraction.py     ← 手順① 生データから試行を切り出す
├── prepare_openbci_mi.py   ← 手順② 運動想起データを作る
├── finetune.py             ← 手順③ 学習して精度をCSV保存
├── visualize.py            ← 学習曲線・混同行列・t-SNEをPNG保存
├── debug_accuracy.py       ← 精度計算のデバッグ用（通常は使わない）
│
├── dataset.py              ← データ読み込みクラス（内部モジュール）
├── utils/
│   ├── utils.py            ← 学習ループ・前処理・結果保存の中核
│   └── channel_list.py     ← 電極名リスト・座標（OpenBCI16_chn_names もここ）
├── model/
│   ├── mlm.py              ← MIRepNet本体（使用中）
│   └── その他7ファイル      ← 比較用の既存モデル（EEGNet等, 現在未使用）
│
├── weight/MIRepNet.pth     ← 事前学習済み重み（基盤モデルの中身, 26MB）
├── data/
│   ├── raw_openbci/        ← 生データ（入力の大元）
│   ├── openbci_own_data/   ← 手順①の中間出力（80試行）
│   └── OpenBCI16/          ← 手順②の最終出力（40試行, finetuneが読む）
└── result/
    ├── acc/                ← 精度CSV
    ├── log/                ← epoch別ログ
    └── viz/                ← PNG画像
```

---

## 3. 実行手順

`卒研` フォルダ・`MIRepNet` フォルダ、どちらで開いていても動く（パスは自動解決）。
以下は `卒研` フォルダから実行する例。

### ① 試行の切り出し
```
python MIRepNet/epoch_extraction.py
```
→ `data/openbci_own_data/X.npy`（80試行×16ch×625サンプル）を生成。
生データを録り直さない限り再実行不要。

### ② 運動想起データの作成
```
python MIRepNet/prepare_openbci_mi.py
```
→ 運動想起(IMAGE)の左右だけ抽出し、8-30Hzフィルタ+250Hzリサンプルして
`data/OpenBCI16/X.npy`（40試行×16ch×1250サンプル）を生成。

### ③ fine-tuning（学習と精度測定）
```
python MIRepNet/finetune.py --dataset_name OpenBCI16 --model_name MIRepNet --epochs 10 --num_exp 1
```
→ `result/acc/` に精度CSV、`result/log/` にログを保存。

主なオプション:

| オプション | 意味 | 既定値 |
|---|---|---|
| `--epochs` | エポック数 | 10 |
| `--num_exp` | 試すseed数（増やすと精度のばらつきを平均で確認できる） | 1 |
| `--lr` | 学習率 | 0.001 |
| `--batch_size` | バッチサイズ | 8 |
| `--val_split` | 検証データの割合 | 0.7 |

### 可視化（グラフを出す場合）
```
python MIRepNet/visualize.py --dataset_name OpenBCI16 --model_name MIRepNet --epochs 10
```
→ `result/viz/` に3枚のPNGを保存:
- `curves.png` … train/valのloss・accuracy推移
- `confusion_matrix.png` … 検証データの混同行列
- `tsne.png` … fine-tuning後の特徴量をt-SNEで2次元表示

---

## 4. 結果の見方と注意点

- **データが少ない**（被験者1名・40試行・seed1個）ため、精度のばらつきは大きい。
  89.29%という数値は「この1回の分割ではchance(50%)より有意に良い」という主張までしかできない。
- 学習曲線を見ると epoch 5 以降は **過学習気味**（train lossはほぼ0, val lossは上昇）。
- 「正確に分離できている」と確証を得るには、**複数日・複数被験者・複数seedの平均**が必要。
  まずは `--num_exp 5` などで複数seedを試して平均±標準偏差を見るのが手軽。

---

## 5. 新しい脳波データを追加するとき

**同じ16chヘッドセットで録ったデータ**なら、電極設定（`utils/channel_list.py`）は変更不要。
変更が必要なのは主に前処理スクリプトの入出力パス:

1. `epoch_extraction.py` … `RAW_PATH` / `STIM_PATH` を新しい生ファイルに、`OUT_DIR` を新フォルダ名に
2. `prepare_openbci_mi.py` … `SRC_DIR`（①のOUT_DIRと一致）/ `DST_DIR`（新データセット名）
3. `utils/utils.py` … `process_and_replace_loader` の分岐に新データセット名を追加、
   `dataset_subjects` 辞書に `新データセット名: 1` を追加

古いデータと比較したい場合は、`DST_DIR`（データセット名）を必ず変えて別フォルダに保存すること。

> 毎回コードを変えずに済むよう「コマンド引数だけで新データを回せる」形への改修も可能。必要になったら対応する。

---

## 6. パイプライン全体像

```
raw_openbci ──①──▶ openbci_own_data ──②──▶ OpenBCI16 ──③──▶ result
 (生データ)         (80試行・全種類)        (40試行・想起のみ)   (精度・ログ・画像)
```
