import argparse
import csv
import json
import random
import time
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

CLASSES = ['door', 'window', 'zone']
SIZE = 96
SEED = 42


def prepare(archive, root):
    # Вырезаем объекты по разметке YOLO, сохраняя исходное разделение.
    root.mkdir(parents=True, exist_ok=True)
    counts = {}
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        for split in ('train', 'valid', 'test'):
            counts[split] = dict.fromkeys(CLASSES, 0)
            for cls in CLASSES:
                (root / split / cls).mkdir(parents=True, exist_ok=True)
            for name in sorted(names):
                if not name.startswith(split + '/images/') or not name.lower().endswith(('.jpg', '.png', '.jpeg')):
                    continue
                import io
                p = Path(name)
                label = f'{split}/labels/{p.stem}.txt'
                with Image.open(io.BytesIO(z.read(name))) as src:
                    im = src.convert('RGB')
                w, h = im.size
                for i, line in enumerate(z.read(label).decode().splitlines()):
                    if not line.strip():
                        continue
                    c, x, y, bw, bh = map(float, line.split())
                    cls = CLASSES[int(c)]
                    x0 = max(0, int(np.floor((x-bw/2)*w)))
                    y0 = max(0, int(np.floor((y-bh/2)*h)))
                    x1 = min(w, int(np.ceil((x+bw/2)*w)))
                    y1 = min(h, int(np.ceil((y+bh/2)*h)))
                    if x1 <= x0 or y1 <= y0:
                        continue
                    crop = im.crop((x0,y0,x1,y1))
                    crop = ImageOps.pad(crop, (SIZE,SIZE), color=(255,255,255))
                    crop.save(root / split / cls / f'{p.stem}_{i}.png')
                    counts[split][cls] += 1
    print('Объекты:', counts)
    (root / 'counts.json').write_text(json.dumps(counts, indent=2), encoding='utf-8')


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for a,b in [(3,32),(32,64),(64,128),(128,256)]:
            layers.extend([nn.Conv2d(a,b,3,padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)])
        self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((2,2)), nn.Flatten(), nn.Linear(1024,128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128,3))

    def forward(self,x):
        return self.net(x)


def run_epoch(model, loader, device, optimizer=None, frozen_bn=False):
    model.train(optimizer is not None)
    if frozen_bn:
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
                m.eval()
    loss_fn = nn.CrossEntropyLoss()
    total = correct = 0
    loss_sum = 0.
    ys, ps = [], []
    with torch.set_grad_enabled(optimizer is not None):
        for x,y in loader:
            x,y = x.to(device),y.to(device)
            if optimizer is not None:
                optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits,y)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            pred = logits.argmax(1)
            total += y.size(0)
            correct += (pred == y).sum().item()
            loss_sum += loss.item()*y.size(0)
            ys.extend(y.cpu().tolist()); ps.extend(pred.cpu().tolist())
    return loss_sum/total, correct/total, ys, ps


def fit(model, loaders, device, phases, name, out):
    history=[]; best=-1.; start=time.perf_counter()
    for phase, epochs, lr in phases:
        if phase == 'head':
            model.requires_grad_(False); model.fc.requires_grad_(True)
        elif phase == 'fine':
            model.load_state_dict(torch.load(out/f'{name}.pt', map_location=device))
            model.layer4.requires_grad_(True)
        opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
        for _ in range(epochs):
            tl,ta,_,_=run_epoch(model,loaders['train'],device,opt,phase!='scratch')
            vl,va,_,_=run_epoch(model,loaders['valid'],device)
            row=dict(epoch=len(history)+1,phase=phase,train_loss=tl,train_accuracy=ta,val_loss=vl,val_accuracy=va)
            history.append(row); print(name,row,flush=True)
            if va>best:
                best=va; torch.save(model.state_dict(),out/f'{name}.pt')
    elapsed=time.perf_counter()-start
    model.load_state_dict(torch.load(out/f'{name}.pt',map_location=device))
    loss,acc,y,p=run_epoch(model,loaders['test'],device)
    with (out/f'{name}_history.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=history[0].keys()); writer.writeheader(); writer.writerows(history)
    report=classification_report(y,p,labels=range(3),target_names=CLASSES,zero_division=0)
    (out/f'{name}_report.txt').write_text(report,encoding='utf-8')
    ConfusionMatrixDisplay.from_predictions(y,p,labels=range(3),display_labels=CLASSES,cmap='Blues')
    plt.title(name); plt.tight_layout(); plt.savefig(out/f'{name}_confusion.png',dpi=150); plt.close()
    return history, dict(model=name,accuracy=accuracy_score(y,p),macro_f1=f1_score(y,p,average='macro'),test_loss=loss,seconds=elapsed,parameters=sum(p.numel() for p in model.parameters()))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--archive',type=Path,default=Path('archive (1).zip'))
    ap.add_argument('--data',type=Path,default=Path('crops'))
    ap.add_argument('--out',type=Path,default=Path('results'))
    ap.add_argument('--epochs',type=int,default=15)
    ap.add_argument('--head-epochs',type=int,default=5)
    ap.add_argument('--batch',type=int,default=64)
    ap.add_argument('--workers',type=int,default=0)
    ap.add_argument('--prepare-only',action='store_true')
    args=ap.parse_args()
    if not 0<args.head_epochs<args.epochs: ap.error('0 < head-epochs < epochs')
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if not (args.data/'counts.json').exists(): prepare(args.archive,args.data)
    if args.prepare_only: return
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('Device:',device)
    args.out.mkdir(parents=True,exist_ok=True)
    norm=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
    train_tf=transforms.Compose([transforms.RandomHorizontalFlip(),transforms.RandomVerticalFlip(),transforms.ToTensor(),norm])
    eval_tf=transforms.Compose([transforms.ToTensor(),norm])
    def loaders():
        g=torch.Generator().manual_seed(SEED)
        return {s:DataLoader(datasets.ImageFolder(args.data/s,transform=train_tf if s=='train' else eval_tf),batch_size=args.batch,shuffle=s=='train',num_workers=args.workers,generator=g,pin_memory=device.type=='cuda') for s in ('train','valid','test')}
    # Загружаем веса ImageNet до начала эксперимента.
    resnet=models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    resnet.fc=nn.Linear(resnet.fc.in_features,3)
    experiments=[('CNN',CNN(),[('scratch',args.epochs,.001)]),('ResNet18',resnet,[('head',args.head_epochs,.001),('fine',args.epochs-args.head_epochs,.0001)])]
    results=[]; histories={}
    for name,model,phases in experiments:
        torch.manual_seed(SEED)
        histories[name],metrics=fit(model.to(device),loaders(),device,phases,name,args.out)
        results.append(metrics); model.cpu()
    with (args.out/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=results[0].keys()); writer.writeheader(); writer.writerows(results)
    for metric in ('accuracy','loss'):
        plt.figure(figsize=(8,5))
        for name,h in histories.items():
            for split,style in [('train','--'),('val','-')]:
                plt.plot([r['epoch'] for r in h],[r[f'{split}_{metric}'] for r in h],style,label=f'{name} {split}')
        plt.xlabel('Epoch'); plt.ylabel(metric); plt.legend(); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(args.out/f'{metric}.png',dpi=150); plt.close()
    print(json.dumps(results,indent=2))

if __name__=='__main__': main()
