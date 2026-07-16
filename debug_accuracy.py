import os
import sys
# このスクリプトがあるフォルダ(MIRepNet)を最優先にして、他所のutils.pyと衝突しないようにする
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from utils.utils import set_seed, process_and_replace_loader
from dataset import EEGDataset
from model.mlm import mlm_mask

args = type('A', (), {})()
args.dataset_name = 'OpenBCI16'
args.subject = 0
args.seed = 666
args.batch_size = 8
args.val_split = 0.7
args.emb_size = 256
args.depth = 6
args.num_classes = 2
args.pretrain_path = os.path.join(BASE_DIR, 'weight', 'MIRepNet.pth')
args.sub = [args.subject]

set_seed(args.seed)
dataset = EEGDataset(args=args)
train_data, val_data = train_test_split(dataset, test_size=args.val_split, random_state=args.seed)
train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)
train_loader = process_and_replace_loader(train_loader, ischangechn=True, dataset=args.dataset_name)
val_loader = process_and_replace_loader(val_loader, ischangechn=True, dataset=args.dataset_name)

for i, (data, labels) in enumerate(train_loader):
    print('batch', i)
    print('data', data.shape, data.dtype)
    print('labels', labels.shape, labels.dtype)
    print('labels unique', torch.unique(labels))
    model = mlm_mask(emb_size=args.emb_size, depth=args.depth, n_classes=args.num_classes, pretrainmode=False, pretrain=args.pretrain_path)
    outputs = model(data)[1]
    print('outputs', outputs.shape)
    _, predicted = torch.max(outputs, 1)
    print('predicted', predicted.shape)
    print('eq shape', (predicted == labels).shape)
    print('eq sum', (predicted == labels).sum().item())
    break
