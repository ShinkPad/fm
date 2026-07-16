"""
data/openbci_own_data/ (epoch_extraction.pyの出力) から
「運動想起(IMAGE)」のみを取り出し、MIRepNet用の左右2クラスデータを作成する。

前提: epoch_extraction.py を先に実行し、以下が存在すること
    data/openbci_own_data/X.npy            (80, 16, 625)  @125Hz
    data/openbci_own_data/labels.npy        (80,)  'RIGHT_MOVIE' etc.

出力 (data/OpenBCI16/ 配下):
    X.npy      (40, 16, 1250)   # 8-30Hzバンドパス, 250Hzへリサンプル(5秒x250Hz)
    labels.npy (40,)             # 'left_hand' / 'right_hand'
"""
import os
import numpy as np
from mne.filter import filter_data, resample

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, 'data', 'openbci_own_data')
DST_DIR = os.path.join(BASE_DIR, 'data', 'OpenBCI16')

X_all = np.load(os.path.join(SRC_DIR, 'X.npy'))            # (80, 16, 625)
labels_all = np.load(os.path.join(SRC_DIR, 'labels.npy'))  # 'RIGHT_MOVIE' etc.

# --- 運動想起(IMAGE)のみ抽出 ---
mask = np.array([lab.endswith('IMAGE') for lab in labels_all])
X = X_all[mask]                     # (40, 16, 625)
labels_raw = labels_all[mask]       # 'RIGHT_IMAGE' / 'LEFT_IMAGE'
labels = np.where(np.char.startswith(labels_raw, 'RIGHT'), 'right_hand', 'left_hand')

print("IMAGE試行数:", X.shape[0], "内訳:", dict(zip(*np.unique(labels, return_counts=True))))

# --- 8-30Hz バンドパスフィルタ (mu/beta帯域, MIRepNet論文の前処理仕様) ---
X_filt = filter_data(X.astype(np.float64), sfreq=125, l_freq=8, h_freq=30, verbose=False)

# --- 125Hz -> 250Hz へリサンプル ---
X_resampled = resample(X_filt, up=2, down=1, axis=-1, verbose=False)  # 625 -> 1250

print("最終shape:", X_resampled.shape)

os.makedirs(DST_DIR, exist_ok=True)
np.save(os.path.join(DST_DIR, 'X.npy'), X_resampled.astype(np.float32))
np.save(os.path.join(DST_DIR, 'labels.npy'), labels)

print(f"保存完了: {os.path.join(DST_DIR, 'X.npy')}, {os.path.join(DST_DIR, 'labels.npy')}")
