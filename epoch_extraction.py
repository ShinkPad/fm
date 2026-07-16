"""
OpenBCI生データ + stim_timestampから、試行ごとのエポックを抽出する。
出力:
    data/openbci_own_data/X.npy      shape = (80, 16, 625)   # 16ch, 5秒 x 125Hz
    data/openbci_own_data/labels.npy shape = (80,)            # 例: 'RIGHT_MOVIE', 'LEFT_IMAGE' ...
    data/openbci_own_data/meta.csv                            # movement(MOVIE/IMAGE), laterality(LEFT/RIGHT), onset_ts
"""
import os
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_PATH = os.path.join(BASE_DIR, "data", "raw_openbci", "OpenBCI-RAW-2023-12-19_14-25-49.txt")
STIM_PATH = os.path.join(BASE_DIR, "data", "raw_openbci", "stim_timestamp2023-12-19_14-26-00.txt")
OUT_DIR = os.path.join(BASE_DIR, "data", "openbci_own_data")
FS = 125          # OpenBCI Cyton+Daisy のサンプリングレート
EPOCH_SEC = 5.0    # 刺激提示時間
N_SAMPLES = int(FS * EPOCH_SEC)  # 625

os.makedirs(OUT_DIR, exist_ok=True)

# --- EEG生データ読み込み ---
eeg = pd.read_csv(RAW_PATH, skiprows=4)
eeg.columns = [c.strip() for c in eeg.columns]
ch_cols = [f'EXG Channel {i}' for i in range(16)]
eeg_ts = eeg['Timestamp'].values
eeg_data = eeg[ch_cols].values  # shape (n_rows, 16)

# --- イベント読み込み ---
stim = pd.read_csv(STIM_PATH, header=None, names=['ts', 'label'])
stim['label'] = stim['label'].str.strip()
events = stim[stim['label'] != 'BLANK'].reset_index(drop=True)

X_list, label_list, meta_rows = [], [], []

for _, row in events.iterrows():
    onset = row['ts']
    label = row['label']  # 例: 'RIGHT_MOVIE'

    start_idx = np.searchsorted(eeg_ts, onset, side='left')
    end_idx = start_idx + N_SAMPLES

    if end_idx > len(eeg_data):
        print(f"skip (範囲外): {label} @ {onset}")
        continue

    segment = eeg_data[start_idx:end_idx, :].T  # -> (16, 625)
    if segment.shape[1] != N_SAMPLES:
        print(f"skip (長さ不一致 {segment.shape}): {label} @ {onset}")
        continue

    laterality, movement = label.split('_')  # 'RIGHT','MOVIE'
    X_list.append(segment)
    label_list.append(label)
    meta_rows.append({'onset_ts': onset, 'laterality': laterality, 'movement': movement, 'label': label})

X = np.stack(X_list, axis=0).astype(np.float32)  # (n_trials, 16, 625)
labels = np.array(label_list)
meta = pd.DataFrame(meta_rows)

np.save(os.path.join(OUT_DIR, 'X.npy'), X)
np.save(os.path.join(OUT_DIR, 'labels.npy'), labels)
meta.to_csv(os.path.join(OUT_DIR, 'meta.csv'), index=False)

print("X shape:", X.shape)
print("labels distribution:\n", meta['label'].value_counts())
print("\nmovement distribution:\n", meta['movement'].value_counts())
print("laterality distribution:\n", meta['laterality'].value_counts())
print("\n各チャンネルの振幅レンジ(最初の試行):")
print(pd.DataFrame(X[0].T, columns=[f'ch{i}' for i in range(16)]).describe().loc[['min','max']].T)
