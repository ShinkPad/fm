"""
finetune.py と同じ設定で1被験者分を学習し、結果をローカルにPNGで保存する。
    result/viz/curves.png            train/val の loss・accuracy 推移
    result/viz/confusion_matrix.png  val セットの混同行列
    result/viz/tsne.png              fine-tuning後の特徴量(pooled)をt-SNEで2次元に落としたもの

使い方:
    python visualize.py --dataset_name OpenBCI16 --model_name MIRepNet --epochs 10
"""
import argparse
import os
import sys
# このスクリプトがあるフォルダ(MIRepNet)を最優先にして、他所のutils.pyと衝突しないようにする
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from utils.utils import process_and_replace_loader, set_seed, train, validate
from dataset import EEGDataset
from model.mlm import mlm_mask


def parse_args():
    p = argparse.ArgumentParser(description='MIRepNet fine-tune 結果のローカル可視化')
    p.add_argument('--dataset_name', default='OpenBCI16')
    p.add_argument('--model_name', default='MIRepNet')
    p.add_argument('--subject', type=int, default=0)
    p.add_argument('--seed', type=int, default=666)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--weight_decay', type=float, default=1e-6)
    p.add_argument('--emb_size', type=int, default=256)
    p.add_argument('--depth', type=int, default=6)
    p.add_argument('--num_classes', type=int, default=2)
    p.add_argument('--val_split', type=float, default=0.7)
    p.add_argument('--pretrain_path', default=os.path.join(BASE_DIR, 'weight', 'MIRepNet.pth'))
    p.add_argument('--out_dir', default=os.path.join(BASE_DIR, 'result', 'viz'))
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(args.seed)

    args.sub = [args.subject]
    dataset = EEGDataset(args=args)

    train_data, val_data = train_test_split(dataset, test_size=args.val_split, random_state=args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)
    train_loader = process_and_replace_loader(train_loader, ischangechn=True, dataset=args.dataset_name)
    val_loader = process_and_replace_loader(val_loader, ischangechn=True, dataset=args.dataset_name)

    # LabelEncoder は文字列を辞書順で 0,1,... に割り当てる (left_hand -> 0, right_hand -> 1)
    n_classes_seen = len(np.unique(dataset.y))
    class_names = ['left_hand', 'right_hand'] if n_classes_seen == 2 else [str(c) for c in range(n_classes_seen)]

    model = mlm_mask(
        emb_size=args.emb_size, depth=args.depth, n_classes=args.num_classes,
        pretrainmode=False, pretrain=args.pretrain_path,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = []
    for epoch in range(args.epochs):
        train_loss, train_acc, curr_lr = train(model, train_loader, criterion, optimizer, device, scheduler)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        history.append(dict(epoch=epoch + 1, train_loss=train_loss, train_acc=train_acc,
                             val_loss=val_loss, val_acc=val_acc, lr=curr_lr))
        print(f"epoch {epoch + 1}/{args.epochs}  train_acc={train_acc:.2f}%  val_acc={val_acc:.2f}%")

    # --- val セットの特徴量(pooled)と予測を回収 ---
    model.eval()
    feats, labels, preds = [], [], []
    with torch.no_grad():
        for data, y in val_loader:
            data = data.to(device)
            pooled, logits = model(data)
            feats.append(pooled.cpu().numpy())
            labels.append(y.numpy())
            preds.append(logits.argmax(dim=1).cpu().numpy())
    feats = np.concatenate(feats, axis=0)
    labels = np.concatenate(labels, axis=0)
    preds = np.concatenate(preds, axis=0)

    # --- 1. Loss / Accuracy 推移 ---
    epochs = [h['epoch'] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [h['train_loss'] for h in history], marker='o', label='train')
    axes[0].plot(epochs, [h['val_loss'] for h in history], marker='o', label='val')
    axes[0].set_title('Loss'); axes[0].set_xlabel('epoch'); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h['train_acc'] for h in history], marker='o', label='train')
    axes[1].plot(epochs, [h['val_acc'] for h in history], marker='o', label='val')
    axes[1].axhline(50, color='gray', linestyle='--', linewidth=1, label='chance (50%)')
    axes[1].set_title('Accuracy (%)'); axes[1].set_xlabel('epoch'); axes[1].set_ylim(0, 105)
    axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.suptitle(f'{args.dataset_name} / {args.model_name} - subject {args.subject}, seed {args.seed}')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, 'curves.png'), dpi=150)
    plt.close(fig)

    # --- 2. 混同行列 ---
    cm = confusion_matrix(labels, preds, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(len(class_names))); ax.set_xticklabels(class_names)
    ax.set_yticks(range(len(class_names))); ax.set_yticklabels(class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                     color='white' if cm[i, j] > cm.max() / 2 else 'black')
    ax.set_xlabel('Predicted'); ax.set_ylabel('True label')
    ax.set_title(f'Confusion matrix (val, n={len(labels)})')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, 'confusion_matrix.png'), dpi=150)
    plt.close(fig)

    # --- 3. t-SNE (fine-tuning後の特徴量) ---
    n = feats.shape[0]
    perplexity = max(2, min(30, n // 3))
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=args.seed, init='pca')
    emb2d = tsne.fit_transform(feats)
    fig, ax = plt.subplots(figsize=(5, 5))
    for cls_idx, name in enumerate(class_names):
        mask = labels == cls_idx
        ax.scatter(emb2d[mask, 0], emb2d[mask, 1], label=name, s=45, alpha=0.85)
    ax.set_title(f't-SNE of fine-tuned embeddings (val, perplexity={perplexity})')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, 'tsne.png'), dpi=150)
    plt.close(fig)

    print(f"\n保存完了: {args.out_dir}/curves.png, confusion_matrix.png, tsne.png")


if __name__ == '__main__':
    main()
