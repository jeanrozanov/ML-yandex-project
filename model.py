import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from torchvision import transforms
from PIL import Image
import pandas as pd
import numpy as np
import os
from tqdm import tqdm
import random

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class HighPassFilter(nn.Module):
    def __init__(self):
        super().__init__()
        kernel = torch.tensor([[[[-1,-1,-1],[-1,8,-1],[-1,-1,-1]]]], dtype=torch.float32)
        self.register_buffer('kernel', kernel.repeat(3,1,1,1))

    def forward(self, x):
        high = F.conv2d(x, self.kernel, padding=1, groups=3)
        return torch.cat([x, high], dim=1)

class FFTBlock(nn.Module):
    def forward(self, x):
        return torch.abs(torch.fft.fft2(x))

class SEBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, ch//16),
            nn.ReLU(),
            nn.Linear(ch//16, ch),
            nn.Sigmoid()
        )

    def forward(self, x):
        w = self.fc(x).view(x.size(0), x.size(1), 1, 1)
        return x * w

class Block(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)

        self.short = nn.Sequential()
        if stride != 1 or in_c != out_c:
            self.short = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride, bias=False),
                nn.BatchNorm2d(out_c)
            )

        self.se = SEBlock(out_c)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out += self.short(x)
        return F.relu(out)

class AttentionPool(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.att = nn.Conv2d(in_ch, 1, 1)

    def forward(self, x):
        w = torch.softmax(self.att(x).flatten(2), dim=-1)
        x = x.flatten(2)
        return (x * w).sum(dim=-1)

class Model(nn.Module):
    def __init__(self):
        super().__init__()

        self.hpf = HighPassFilter()
        self.fft = FFTBlock()

        self.conv = nn.Sequential(
            nn.Conv2d(6, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.l1 = Block(32, 64, 2)
        self.l2 = Block(64, 128, 2)
        self.l3 = Block(128, 256, 2)
        self.l4 = Block(256, 512, 2)

        self.pool = AttentionPool(512)

        self.fft_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(3, 32),
            nn.ReLU()
        )

        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(512*2 + 32, 1)

    def forward_once(self, x):
        x = self.hpf(x)
        x = self.conv(x)
        x = self.l1(x)
        x = self.l2(x)
        x = self.l3(x)
        x = self.l4(x)
        return self.pool(x)

    def forward(self, x):
        x_small = F.interpolate(x, scale_factor=0.5, mode='bilinear')

        x1 = self.forward_once(x)
        x2 = self.forward_once(x_small)

        fft_feat = self.fft(x)
        fft_feat = self.fft_fc(fft_feat)

        x = torch.cat([x1, x2, fft_feat], dim=1)
        x = self.drop(x)

        return self.fc(x)

class FocalBCE(nn.Module):
    def __init__(self, pos_weight, gamma=2):
        super().__init__()
        self.pos_weight = pos_weight
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight, reduction='none'
        )
        pt = torch.exp(-bce)
        return ((1 - pt) ** self.gamma * bce).mean()

class DatasetDF(Dataset):
    def __init__(self, df, path, tfm):
        self.df = df.reset_index(drop=True)
        self.path = path
        self.tfm = tfm

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(os.path.join(self.path, f"{row['id']}.jpg")).convert('RGB')
        img = self.tfm(img)
        label = torch.tensor(row['label'], dtype=torch.float32)
        return img, label

class TestDataset(Dataset):
    def __init__(self, ids, path, tfm):
        self.ids = ids
        self.path = path
        self.tfm = tfm

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = Image.open(os.path.join(self.path, f"{self.ids[i]}.jpg")).convert('RGB')
        return self.tfm(img)

def get_tfms(size):
    train = transforms.Compose([
        transforms.Resize((size,size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(0.3,0.3,0.3,0.1),
        transforms.RandomGrayscale(p=0.1),
        transforms.GaussianBlur(3),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    val = transforms.Compose([
        transforms.Resize((size,size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    return train, val

def train_epoch(model, loader, opt, crit, device):
    model.train()
    total = 0

    for x,y in tqdm(loader):
        x,y = x.to(device), y.to(device)

        opt.zero_grad()
        out = model(x).squeeze()
        loss = crit(out, y)

        loss.backward()
        opt.step()

        total += loss.item()

    return total / len(loader)

def validate(model, loader, device):
    model.eval()
    preds, labels = [], []

    with torch.no_grad():
        for x,y in loader:
            x = x.to(device)
            out = torch.sigmoid(model(x).squeeze()).cpu().numpy()
            preds.extend(out)
            labels.extend(y.numpy())

    best_f1, best_thr = 0, 0.5

    for t in np.arange(0.2, 0.9, 0.01):
        p = (np.array(preds)>t).astype(int)
        f1 = f1_score(labels, p)
        if f1 > best_f1:
            best_f1, best_thr = f1, t

    return best_f1, best_thr

def predict(model, loader, device):
    model.eval()
    preds = []

    with torch.no_grad():
        for x in loader:
            x = x.to(device)
            preds.extend(torch.sigmoid(model(x).squeeze()).cpu().numpy())

    return np.array(preds)

def main():
    set_seed()

    SAVE_PATH = "/kaggle/working"
    os.makedirs(SAVE_PATH, exist_ok=True)

    base = "/kaggle/input"
    for root,dirs,_ in os.walk(base):
        if "train_images" in dirs:
            base = root
            break

    df = pd.read_csv(os.path.join(base,"train_solution.csv"), names=['id','label'])
    train_df, val_df = train_test_split(df, test_size=0.2, stratify=df.label)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    train_tfm, val_tfm = get_tfms(224)

    train_ds = DatasetDF(train_df, os.path.join(base,"train_images"), train_tfm)
    val_ds = DatasetDF(val_df, os.path.join(base,"train_images"), val_tfm)

    train_dl = DataLoader(train_ds, 128, shuffle=True, num_workers=4)
    val_dl = DataLoader(val_ds, 128, shuffle=False, num_workers=4)

    model = Model().to(device)

    pos = (df.label==1).sum()
    neg = (df.label==0).sum()
    pos_weight = torch.tensor([neg/pos]).to(device)

    crit = FocalBCE(pos_weight)
    opt = Adam(model.parameters(), lr=1e-3)

    best_f1 = 0
    best_thr = 0.5

    for e in range(25):
        print(f"\nEpoch {e+1}")

        loss = train_epoch(model, train_dl, opt, crit, device)
        f1, thr = validate(model, val_dl, device)

        print(f"Loss: {loss:.4f} | F1: {f1:.4f} | thr: {thr:.2f}")

        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr

            torch.save(model.state_dict(), f"{SAVE_PATH}/best_model.pth")
            np.save(f"{SAVE_PATH}/best_thr.npy", best_thr)

    print("BEST F1:", best_f1)

    model.load_state_dict(torch.load(f"{SAVE_PATH}/best_model.pth", map_location=device))
    best_thr = np.load(f"{SAVE_PATH}/best_thr.npy")

    test_path = os.path.join(base, "test_images")
    test_ids = sorted([int(f.split('.')[0]) for f in os.listdir(test_path)])

    test_ds = TestDataset(test_ids, test_path, val_tfm)
    test_dl = DataLoader(test_ds, 128, shuffle=False)

    preds = predict(model, test_dl, device)
    labels = (preds > best_thr).astype(int)

    sub = pd.DataFrame({
        "Id": test_ids,
        "target_feature": labels
    })

    sub.to_csv(f"{SAVE_PATH}/submission.csv", index=False, header=False)

    print("\nFILES:")
    print(os.listdir(SAVE_PATH))

if __name__ == "__main__":
    main()
