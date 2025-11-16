import argparse
import copy
import math
import os
import random
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, ConcatDataset, random_split
from torchvision import datasets, transforms
from torchvision.datasets import ImageFolder


# -----------------------------------------------------------------------------
# Utils & Reproducibility
# -----------------------------------------------------------------------------

def set_seed(seed: int = 42):
    """Sets the seed for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class AverageMeter:
    """Computes and stores the average and current value."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum, self.cnt = 0.0, 0

    def update(self, val, n=1):
        self.sum += float(val) * n
        self.cnt += n

    @property
    def avg(self):
        return self.sum / max(1, self.cnt)


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    """Calculates the accuracy of predictions."""
    return (logits.argmax(dim=1) == y).float().mean().item()


# -----------------------------------------------------------------------------
# Gradient Reversal Layer (GRL) & Model Architecture
# -----------------------------------------------------------------------------

class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x, lambd=1.0):
    return GradReverse.apply(x, lambd)


def cdan_lambda_schedule(global_step: int, max_steps: int, gamma: float = 10.0) -> float:
    p = float(global_step) / float(max_steps)
    return 2.0 / (1.0 + math.exp(-gamma * p)) - 1.0

class RandomizedMultilinearMap(nn.Module):
    """
    Thực hiện phép xấp xỉ đa tuyến tính ngẫu nhiên (Randomized Multilinear Map) T_odot.
    T_odot(f, g) = (1/sqrt(d)) * (R_f * f) * (R_g * g)
    """
    def __init__(self, in_dim_f: int, in_dim_g: int, out_dim: int = 1250):
        super().__init__()
        self.out_dim = out_dim
        
        # Tạo các ma trận ngẫu nhiên R_f và R_g
        # Chúng ta dùng register_buffer để chúng được lưu cùng model
        # và được chuyển sang GPU (.to(device)) nhưng *không* được huấn luyện.
        rand_f = torch.randn(in_dim_f, out_dim)
        rand_g = torch.randn(in_dim_g, out_dim)
        
        self.register_buffer("R_f", rand_f)
        self.register_buffer("R_g", rand_g)

    def forward(self, f: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        # f có shape [N, in_dim_f]
        # g có shape [N, in_dim_g]
        
        # (R_f * f) -> [N, out_dim]
        f_proj = f @ self.R_f 
        
        # (R_g * g) -> [N, out_dim]
        g_proj = g @ self.R_g
        
        # Phép nhân element-wise (Hadamard product)
        h = f_proj * g_proj
        
        # Chuẩn hóa
        return h / (self.out_dim ** 0.5)

class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=5), nn.BatchNorm2d(64), nn.MaxPool2d(2), nn.ReLU(True),
            nn.Conv2d(64, 50, kernel_size=5), nn.BatchNorm2d(50), nn.Dropout2d(), nn.MaxPool2d(2), nn.ReLU(True)
        )
        self.flatten = nn.Flatten()

    def forward(self, x):
        return self.flatten(self.conv(x))


class LabelClassifier(nn.Module):
    def __init__(self, in_dim: int = 1250, num_classes: int = 10):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, 100), nn.BatchNorm1d(100), nn.ReLU(True), nn.Dropout2d(), # Dropout2d in 1d not error, it's a trick regularization
            nn.Linear(100, 100), nn.BatchNorm1d(100), nn.ReLU(True),
            nn.Linear(100, num_classes), nn.LogSoftmax(dim=1)
        )

    def forward(self, features):
        return self.fc(features)


class DomainClassifier(nn.Module):
    def __init__(self, in_dim: int = 1250):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, 100), 
            nn.BatchNorm1d(100), nn.ReLU(True),
            nn.Linear(100, 2), nn.LogSoftmax(dim=1)
        )

    def forward(self, h, lambd=1.0):
        return self.fc(grad_reverse(h, lambd))


class CDAN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.feat = FeatureExtractor()
        self.label = LabelClassifier(in_dim=1250, num_classes=num_classes)
        
        # --- THÊM MODULE MỚI ---
        self.multilinear_map = RandomizedMultilinearMap(
            in_dim_f=1250, 
            in_dim_g=num_classes, 
            out_dim=1250
        )
        
        # --- CẬP NHẬT MODULE DOMAIN ---
        self.domain = DomainClassifier()

    def forward(self, x, lambd=1.0):
        f = self.feat(x)
        g_logits = self.label(f)
        
        # Cần g_prob (xác suất) để đưa vào map
        g_prob = torch.exp(g_logits) 
        
        # Tính h
        h = self.multilinear_map(f, g_prob)
        
        # D nhận h thay vì f
        domain_output = self.domain(h, lambd) 
        
        return g_logits, domain_output

    def features(self, x):
        return self.feat(x)

    @torch.no_grad()
    def get_top_features(self, x):
        raw_features = self.feat(x)
        top_feature_extractor = nn.Sequential(*list(self.label.fc.children())[:-2])
        return top_feature_extractor(raw_features)


# -----------------------------------------------------------------------------
# Data Loading & Early Stopping
# -----------------------------------------------------------------------------

def get_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    mnist_tf = transforms.Compose([
        transforms.Resize(32),
        transforms.Grayscale(3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.1307] * 3, std=[0.3081] * 3)
    ])
    mnistm_tf = transforms.Compose([
        transforms.Resize(32),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3)
    ])
    return mnist_tf, mnistm_tf


def build_loaders(mnistm_root, batch_size, num_workers, tgt_split, seed):
    set_seed(seed)
    mnist_tf, mnistm_tf = get_transforms()

    src_train_full = datasets.MNIST("./data", train=True, download=True, transform=mnist_tf)
    src_test = datasets.MNIST("./data", train=False, download=True, transform=mnist_tf)
    n_train = int(0.9 * len(src_train_full))
    n_val = len(src_train_full) - n_train
    src_train, src_val = random_split(src_train_full, [n_train, n_val], generator=torch.Generator().manual_seed(seed))

    train_dir = os.path.join(mnistm_root, "training")
    test_dir = os.path.join(mnistm_root, "testing")
    if not (os.path.isdir(train_dir) and os.path.isdir(test_dir)):
        raise FileNotFoundError(f"Cannot find '{train_dir}' and '{test_dir}'.")

    tgt_full = ConcatDataset([ImageFolder(train_dir, mnistm_tf), ImageFolder(test_dir, mnistm_tf)])
    t_train, t_val, t_test = [int(p * len(tgt_full)) for p in tgt_split]
    t_test += len(tgt_full) - sum((t_train, t_val, t_test))
    tgt_train, tgt_val, tgt_test = random_split(tgt_full, [t_train, t_val, t_test], generator=torch.Generator().manual_seed(seed))

    def create_loader(ds, is_train):
        return DataLoader(ds, batch_size, shuffle=is_train, num_workers=num_workers, pin_memory=True, drop_last=is_train)

    return {
        "src_train": create_loader(src_train, True), "src_val": create_loader(src_val, False), "src_test": create_loader(src_test, False),
        "tgt_train": create_loader(tgt_train, True), "tgt_val": create_loader(tgt_val, False), "tgt_test": create_loader(tgt_test, False)
    }


class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.0, warmup_epochs=0):
        self.patience = patience
        self.min_delta = min_delta
        self.warmup_epochs = warmup_epochs
        self.best_loss = float("inf")
        self.counter = 0
        self.best_state = None

    def step(self, current_epoch, val_loss, model):
        # Skip checking during warmup period
        if current_epoch < self.warmup_epochs:
            return False

        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_state = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
        return self.counter >= self.patience


# -----------------------------------------------------------------------------
# Training & Evaluation Functions
# -----------------------------------------------------------------------------

def calculate_entropy_weights(g_logits: torch.Tensor) -> torch.Tensor:
    """
    Tính trọng số entropy w(H(g)) = 1 + exp(-H(g)) cho CDAN+E.
   
    """
    g_prob = torch.exp(g_logits) # [N, C]
    
    # Tính Entropy H(g) = - sum(g_prob * g_log_prob)
    # Chúng ta dùng g_logits (là log_prob) để tránh tính log(0)
    H_g = -torch.sum(g_prob * g_logits, dim=1) # [N]
    
    w = 1.0 + torch.exp(-H_g) # [N]
    
    # .detach() RẤT QUAN TRỌNG:
    # Trọng số không nên truyền gradient ngược về G
    return w.detach()

def train_source_only_one_epoch(model, opt, device, loader):
    model.train()
    ce_loss = nn.NLLLoss()
    meter = AverageMeter()
    for x_s, y_s in loader:
        x_s, y_s = x_s.to(device), y_s.to(device)
        opt.zero_grad()
        y_s_logits, _ = model(x_s, lambd=0)
        loss = ce_loss(y_s_logits, y_s)
        loss.backward()
        opt.step()
        meter.update(loss.item(), x_s.size(0))
    return meter.avg

def train_cdan_one_epoch(model, opt, device, loaders, epoch, total_epochs, gamma, dom_weight):
    model.train()
    ce_loss = nn.NLLLoss()
    # THAY ĐỔI: Chúng ta cần NLLLoss không rút gọn để tính trọng số
    ce_loss_weighted = nn.NLLLoss(reduction='none') 
    
    src_iter = iter(loaders["src_train"])
    tgt_iter = iter(loaders["tgt_train"])
    n_iter = min(len(src_iter), len(tgt_iter))
    log = {"cls_loss": AverageMeter(), "dom_loss": AverageMeter()}

    for i in range(n_iter):
        x_s, y_s = next(src_iter)
        x_t, _ = next(tgt_iter)
        x_s, y_s, x_t = x_s.to(device), y_s.to(device), x_t.to(device)

        lambd = cdan_lambda_schedule(epoch * n_iter + i, total_epochs * n_iter, gamma)
        opt.zero_grad()

        # --- BƯỚC 1: Tính f và g cho cả hai miền ---
        f_s = model.features(x_s)
        f_t = model.features(x_t)
        
        y_s_logits = model.label(f_s) # g_s (log-prob)
        y_t_logits = model.label(f_t) # g_t (log-prob) (MỚI)

        # --- BƯỚC 2: Tính h = T(f, g) ---
        g_s_prob = torch.exp(y_s_logits)
        g_t_prob = torch.exp(y_t_logits)
        
        h_s = model.multilinear_map(f_s, g_s_prob) #
        h_t = model.multilinear_map(f_t, g_t_prob) #

        # --- BƯỚC 3: Tính dự đoán Domain (D nhận h thay vì f) ---
        d_s_logits = model.domain(h_s, lambd)
        d_t_logits = model.domain(h_t, lambd)

        # --- BƯỚC 4: Tính Trọng số Entropy (CDAN+E) ---
        w_s = calculate_entropy_weights(y_s_logits) #
        w_t = calculate_entropy_weights(y_t_logits) #

        # --- BƯỚC 5: Tính các hàm Loss ---
        
        # 5a. Classification Loss (không đổi)
        classification_loss = ce_loss(y_s_logits, y_s)

        # 5b. Domain Loss (CÓ TRỌNG SỐ)
        d_s_labels = torch.zeros(x_s.size(0), dtype=torch.long, device=device)
        d_t_labels = torch.ones(x_t.size(0), dtype=torch.long, device=device)
        
        # Tính loss trên từng mẫu, sau đó nhân trọng số, rồi lấy trung bình
        loss_D_s = (w_s * ce_loss_weighted(d_s_logits, d_s_labels)).mean()
        loss_D_t = (w_t * ce_loss_weighted(d_t_logits, d_t_labels)).mean()
        domain_loss = loss_D_s + loss_D_t

        # 5c. Total Loss (không đổi)
        total_loss = classification_loss + dom_weight * domain_loss
        
        total_loss.backward()
        opt.step()

        log["cls_loss"].update(classification_loss.item(), x_s.size(0))
        log["dom_loss"].update(domain_loss.item(), x_s.size(0) + x_t.size(0))

    return {k: v.avg for k, v in log.items()}


@torch.no_grad()
def evaluate_source(model, loader, device):
    model.eval()
    ce_loss = nn.NLLLoss()
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, _ = model(x, lambd=0)
        loss_meter.update(ce_loss(logits, y).item(), x.size(0))
        acc_meter.update(accuracy(logits, y), x.size(0))
    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def evaluate_target(model, loader, device):
    model.eval()
    meter = AverageMeter()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, _ = model(x, lambd=0)
        meter.update(accuracy(logits, y), x.size(0))
    return meter.avg


@torch.no_grad()
def evaluate_domain_accuracy(model, loaders, device):
    model.eval()
    meter = AverageMeter()
    src_iter = iter(loaders["src_test"])
    tgt_iter = iter(loaders["tgt_test"])
    n_iter = min(len(src_iter), len(tgt_iter))

    for _ in range(n_iter):
        x_s, _ = next(src_iter)
        x_t, _ = next(tgt_iter)
        x_s, x_t = x_s.to(device), x_t.to(device)

        d_s_labels = torch.zeros(x_s.size(0), dtype=torch.long, device=device)
        d_t_labels = torch.ones(x_t.size(0), dtype=torch.long, device=device)

        _, d_s_logits = model(x_s, lambd=0)
        _, d_t_logits = model(x_t, lambd=0)

        meter.update(accuracy(d_s_logits, d_s_labels), x_s.size(0))
        meter.update(accuracy(d_t_logits, d_t_labels), x_t.size(0))
    return meter.avg


@torch.no_grad()
def visualize_tsne_like_paper(model, loaders, device, title, filename, max_samples=1000):
    print(f"Generating t-SNE plot: {title}...")
    model.eval()

    def extract_top_features(loader, limit):
        features = []
        count = 0
        for x, _ in loader:
            if count >= limit:
                break
            # Cắt bớt batch cuối để đúng số lượng limit
            remain = limit - count
            x = x[:remain]
            f = model.get_top_features(x.to(device)).cpu().numpy()
            features.append(f)
            count += x.size(0)
        return np.concatenate(features, axis=0)

    # Lấy đúng 1/2 từ source, 1/2 từ target
    per_domain = max_samples // 2
    src_features = extract_top_features(loaders["src_test"], per_domain)
    tgt_features = extract_top_features(loaders["tgt_test"], per_domain)

    all_features = np.concatenate([src_features, tgt_features], axis=0)
    all_domains = np.concatenate([
        np.zeros(src_features.shape[0], dtype=int),
        np.ones(tgt_features.shape[0], dtype=int)
    ])

    # ----- Chuẩn hoá feature trước khi đưa vào t-SNE -----
    scaler = StandardScaler()
    all_features_std = scaler.fit_transform(all_features)

    # ----- t-SNE với hyper-parameter “gắt” hơn để lộ cụm rõ -----
    tsne = TSNE(
        n_components=2,
        init='pca',
        perplexity=40.0,          # 5–50; với ~1000 điểm thì 30–50 thường OK
        learning_rate=200.0,      # tránh bị “ball” hoặc đám mây nén chặt
        max_iter=3000,              # nhiều vòng hơn cho hội tụ tốt
        early_exaggeration=20.0,  # tăng khoảng cách giữa các cụm
        random_state=42,
    )
    features_2d = tsne.fit_transform(all_features_std)

    # Chuyển domain sang label chữ cho dễ đọc & legend chuẩn
    domain_labels = np.where(all_domains == 0,
                             "Source (MNIST)",
                             "Target (MNIST-M)")

    plt.figure(figsize=(8, 8))
    sns.scatterplot(
        x=features_2d[:, 0],
        y=features_2d[:, 1],
        hue=domain_labels,
        style=domain_labels,   # marker khác nhau cho 2 domain
        s=20,
        alpha=0.8,
        linewidth=0.1,
        edgecolor=None,
    )
    plt.title(title, fontsize=16)
    plt.xticks([])
    plt.yticks([])
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(filename, dpi=300)  # dpi cao cho cụm sắc nét hơn
    plt.close()
    print(f"Saved plot to: {filename}")

# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="CDAN for MNIST -> MNIST-M with Source-Only Baseline")
    parser.add_argument("--mnistm-root", type=str, required=True, help="Path to MNIST-M dataset folder")
    parser.add_argument("--epochs", type=int, default=50, help="Epochs for EACH phase (Source-Only and CDAN)")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=os.cpu_count())
    parser.add_argument("--gamma", type=float, default=10.0)
    parser.add_argument("--dom-weight", type=float, default=1.0, help="Weight for domain loss.")
    parser.add_argument("--tgt-split", type=float, nargs=3, default=(0.8, 0.1, 0.1))
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--warmup-epochs", type=int, default=10, help="Epochs to wait before activating early stopping for CDAN.")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    loaders = build_loaders(args.mnistm_root, args.batch_size, args.num_workers, args.tgt_split, args.seed)

    # =========================================================================
    #   PHASE 1: SOURCE-ONLY BASELINE TRAINING
    # =========================================================================
    print("\n" + "="*80)
    print(" " * 25 + "PHASE 1: SOURCE-ONLY BASELINE")
    print("="*80)
    
    model_source_only = CDAN(num_classes=10).to(device)
    opt_source_only = torch.optim.AdamW(model_source_only.parameters(), lr=args.lr)
    early_stopper_so = EarlyStopping(patience=args.patience)

    for epoch in range(args.epochs):
        train_loss = train_source_only_one_epoch(model_source_only, opt_source_only, device, loaders["src_train"])
        val_loss, val_acc = evaluate_source(model_source_only, loaders["src_val"], device)
        print(f"[Source-Only] Epoch {epoch+1:02d}: Train Loss={train_loss:.4f} | Val Loss={val_loss:.4f} | Val Acc={val_acc*100:.2f}%")
        if early_stopper_so.step(epoch, val_loss, model_source_only):
            print("Early stopping triggered.")
            break
            
    if early_stopper_so.best_state:
        model_source_only.load_state_dict(early_stopper_so.best_state)

    print("\n--- Evaluating Source-Only Baseline Model ---")
    _, src_test_acc = evaluate_source(model_source_only, loaders["src_test"], device)
    tgt_test_acc_baseline = evaluate_target(model_source_only, loaders["tgt_test"], device)
    print(f"  Source (MNIST) Test Accuracy:   {src_test_acc*100:.2f}%")
    print(f"  Target (MNIST-M) Test Accuracy: {tgt_test_acc_baseline*100:.2f}%  <-- DOMAIN GAP")

    # =========================================================================
    #   PHASE 2: DOMAIN ADAPTATION WITH CDAN
    # =========================================================================
    print("\n" + "="*80)
    print(" " * 27 + "PHASE 2: CDAN TRAINING")
    print("="*80)
    
    model_cdan = CDAN(num_classes=10).to(device)
    opt_cdan = torch.optim.AdamW(model_cdan.parameters(), lr=args.lr, weight_decay=1e-3)
    early_stopper_cdan = EarlyStopping(patience=args.patience, warmup_epochs=args.warmup_epochs)

    visualize_tsne_like_paper(model_cdan, loaders, device, "Before Adaptation", "tsne_paper_before.png")

    for epoch in range(args.epochs):
        train_log = train_cdan_one_epoch(model_cdan, opt_cdan, device, loaders, epoch, args.epochs, args.gamma, args.dom_weight)
        src_val_loss, src_val_acc = evaluate_source(model_cdan, loaders["src_val"], device)
        tgt_val_acc = evaluate_target(model_cdan, loaders["tgt_val"], device)
        dom_val_acc = evaluate_domain_accuracy(model_cdan, loaders, device)
        
        should_stop = early_stopper_cdan.step(epoch, src_val_loss, model_cdan)
        
        print(
            f"[CDAN] Epoch {epoch+1:02d}: "
            f"cls_loss={train_log['cls_loss']:.3f} | dom_loss={train_log['dom_loss']:.3f} | "
            f"src_val_loss={src_val_loss:.4f} | src_acc={src_val_acc*100:.2f}% | "
            f"tgt_acc={tgt_val_acc*100:.2f}% | dom_acc={dom_val_acc*100:.2f}%"
        )
        
        if should_stop:
            print(f"Early stopping triggered after epoch {epoch+1}.")
            break

    if early_stopper_cdan.best_state:
        model_cdan.load_state_dict(early_stopper_cdan.best_state)

    print("\n--- Final Evaluation After CDAN ---")
    _, src_test_acc_cdan = evaluate_source(model_cdan, loaders["src_test"], device)
    tgt_test_acc_cdan = evaluate_target(model_cdan, loaders["tgt_test"], device)
    dom_acc_after = evaluate_domain_accuracy(model_cdan, loaders, device)
    
    print(f"  Source (MNIST) Test Accuracy:   {src_test_acc_cdan*100:.2f}%")
    print(f"  Target (MNIST-M) Test Accuracy: {tgt_test_acc_cdan*100:.2f}%")
    print(f"  Final Domain Accuracy:          {dom_acc_after*100:.2f}% (Closer to 50% is better)")
    improvement = tgt_test_acc_cdan - tgt_test_acc_baseline
    print(f"\n  IMPROVEMENT over Source-Only: +{improvement*100:.2f}%")

    visualize_tsne_like_paper(model_cdan, loaders, device, "After Adaptation", "tsne_paper_after.png")
    
    save_path = "checkpoints/best_cdan_final.pth"
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model_cdan.state_dict(), save_path)
    print(f"\nModel saved to {save_path}")


if __name__ == "__main__":
    main()
