# updated_training.py
import os
import time
import psutil
import torch
import random
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support
)
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from PIL import Image, UnidentifiedImageError
import matplotlib.pyplot as plt
from CNN_MLP import CNN_MLP     # model
from leap2_code import HandPoseDataset  # parser
from pytorch_lightning.callbacks import RichProgressBar, Callback

# Config
SEED = 42
subject_ids = [f"{i:03d}" for i in range(1, 22)]
dataset_path = "Multiview_Leap2_Hand_Pose_Dataset"
landmark_pca_dim = 20
batch_size = 16
epochs = 25
df_path = "updated_results.csv"
os.makedirs("confusions", exist_ok=True)




CLASS_NAMES = [
    "OpenPalm", "ClosedFist", "One", "Two", "Three", "Four", "Stop", "Like", "Dislike",
    "Call", "OK", "Spiderman", "Rock", "Tiger", "Spok", "L", "C"
]

# 1 Seed fixator : With the same seed, in order to ensure fair and to make our  experiment honest,
#  model will always run with the same initial weights,


import os, psutil

def total_rss_mb():
    parent = psutil.Process(os.getpid())
    rss = 0
    try:
        rss += parent.memory_info().rss
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    for p in parent.children(recursive=True):
        try:
            if p.is_running():
                rss += p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return rss / (1024**2)

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# 2  Checking npy and jpg if file damaged -> skip
def filter_broken_samples(samples):
    filtered = []
    for s in tqdm(samples, desc="Filtering broken samples"):
        try:
            _ = np.load(s["landmarks_horizontal"])
            _ = np.load(s["landmarks_vertical"])
            _ = Image.open(s["image_horizontal_left"])
            _ = Image.open(s["image_vertical_left"])
            filtered.append(s)
        except (FileNotFoundError, UnidentifiedImageError, ValueError, OSError):
            continue
    return filtered


#  3  Normalization + PCA ONLY on train, then apply the same parameters to test.
#  Returns COPIES of sample lists, where the landmark values are replaced with already-transformed NumPy vectors
#  (not file paths).
#  Important details:
#  Normalization: feature-wise Min-Max on train: (x - min) / (max - min + 1e-8)
#  PCA: fit on train, transform, train, and test
#  Separately for "landmarks_horizontal" and "landmarks_vertical"
def fit_normalize_and_pca(train_samples, test_samples, n_components):
    # take vertical/horizontal landmarks make their copies in order to not spoil original samples
    keys = ["landmarks_horizontal", "landmarks_vertical"]
    train_cloned = [s.copy() for s in train_samples]
    test_cloned = [s.copy() for s in test_samples]

    # Collect X_train/X_test matrices from files or already loaded arrays
    for key in keys:
        # MinMax  train(for each feature)
        X_train = np.stack([np.load(s[key]) for s in train_cloned])
        X_test = np.stack([np.load(s[key]) for s in test_cloned])

        min_, max_ = X_train.min(0), X_train.max(0)
        X_train = (X_train - min_) / (max_ - min_ + 1e-8)
        X_test = (X_test - min_) / (max_ - min_ + 1e-8)

        # PCA: fit  train, transform  test
        pca = PCA(n_components=n_components)
        X_train = pca.fit_transform(X_train)
        X_test = pca.transform(X_test)

        # put back into the clones of the dictionaries WHERE we store not path, just arrays!
        for i in range(len(train_cloned)):
            train_cloned[i][key] = X_train[i]
        for i in range(len(test_cloned)):
            test_cloned[i][key] = X_test[i]

    return train_cloned, test_cloned

#  Simple Dataset over the samples list after PCA normalization. Loads:
# - landmarks (now Numpy arrays after fit_normalize_and_pca_exact),
# - images (PIL→Tensor).
# Returns a dictionary of tensors for the model.
class SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, samples, transforms):
        self.samples = samples
        self.transforms = transforms
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        s = self.samples[idx]
        # Images: Paths → PIL → Tensor [1, 224, 224]
        return {
            "image_horizontal_left": self.transforms(Image.open(s["image_horizontal_left"])),
            "image_vertical_left":   self.transforms(Image.open(s["image_vertical_left"])),
            "landmarks_horizontal":  torch.tensor(s["landmarks_horizontal"], dtype=torch.float32),
            "landmarks_vertical":    torch.tensor(s["landmarks_vertical"],   dtype=torch.float32),
            "label":                 torch.tensor(s["label"], dtype=torch.long)
        }

# Confusion matrix
def save_confusion_heatmap(cm: np.ndarray, path_png: str, title: str = "", class_names=None):
    plt.figure(figsize=(12, 10))
    plt.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.title(title)
    plt.colorbar()
    num_classes = cm.shape[0]
    ticks = np.arange(num_classes)
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]
    plt.xticks(ticks, class_names, rotation=45, ha='right')
    plt.yticks(ticks, class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    # for i in range(num_classes):
    #     for j in range(num_classes):
    #         plt.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=7, color="black")

    plt.tight_layout()
    plt.savefig(path_png, dpi=300)
    plt.close()


#  Peak memory RAM (RSS) and GPU allocated&reserved
class PeakMemCallback(Callback):
    def __init__(self):
        super().__init__()
        self.proc = psutil.Process()
        self.peak_cpu_mb = 0.0
        self.peak_gpu_alloc_mb = 0.0
        self.peak_gpu_reserved_mb = 0.0

    def _update_cpu(self):
        rss_mb = self.proc.memory_info().rss / (1024 ** 2)
        if rss_mb > self.peak_cpu_mb:
            self.peak_cpu_mb = rss_mb

    def _update_gpu(self):
        if torch.cuda.is_available():
            alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
            reserved = torch.cuda.max_memory_reserved() / (1024 ** 2)
            if alloc > self.peak_gpu_alloc_mb:
                self.peak_gpu_alloc_mb = alloc
            if reserved > self.peak_gpu_reserved_mb:
                self.peak_gpu_reserved_mb = reserved

    def on_fit_start(self, trainer, pl_module):
        self._update_cpu()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self._update_gpu()

    def on_train_batch_start(self, *a, **k): self._update_cpu(); self._update_gpu()
    def on_train_batch_end(self, *a, **k):   self._update_cpu(); self._update_gpu()
    def on_validation_batch_start(self, *a, **k): self._update_cpu(); self._update_gpu()
    def on_validation_batch_end(self, *a, **k):   self._update_cpu(); self._update_gpu()

    def on_fit_end(self, trainer, pl_module):
        self._update_cpu(); self._update_gpu()

# 4 MAIN
def main():
    set_seed(SEED)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("Using device:", torch.cuda.get_device_name(0))
    else:
        print("Running on CPU only")

    # Take whole dataset take only and left hand then filter damaged samples(by calling function above)
    full_dataset = HandPoseDataset(dataset_path=dataset_path, images_needed="left", img_size=224)
    samples = [s for s in full_dataset.samples if s["hand"] == "Left_Hand"]
    samples = filter_broken_samples(samples)
    print("Valid after filtering:", len(samples))

    # Dividing into subjects then save initial weights
    subject_to_samples = {sid: [s for s in samples if s["subject_id"] == sid] for sid in subject_ids}
    results = []
    start_all = time.time()
    torch.save(CNN_MLP(landmarks_input_dim=landmark_pca_dim * 2).state_dict(), "updated_initial_weights.pth")

    # For general ci/accuracy/precision/f1
    total_correct = 0
    total_test = 0
    agg_cm = np.zeros((17, 17), dtype=np.int64)
    y_true_all, y_pred_all = [], []

    # Loso cycle 1 for test, 20 for training
    for test_id in subject_ids:
        train_ids = [s for s in subject_ids if s != test_id]
        train_raw = sum([subject_to_samples[sid] for sid in train_ids], [])
        test_raw  = subject_to_samples[test_id]

        # Preparing data and Dataloader and printing size of train-test samples
        train_samples, test_samples = fit_normalize_and_pca(train_raw, test_raw, n_components=landmark_pca_dim)
        transform_fn = full_dataset.images_transforms
        train_ds = SimpleDataset(train_samples, transform_fn)
        test_ds  = SimpleDataset(test_samples,  transform_fn)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader   = DataLoader(test_ds,  batch_size=batch_size, num_workers=0)
        print(f"→ Fold: Train={train_ids}, Test={test_id}")
        print(f"   Train samples: {len(train_samples)}")
        print(f"   Test  samples: {len(test_samples)}")

        # Upload model and start memory
        model = CNN_MLP(landmarks_input_dim=landmark_pca_dim * 2)
        model.load_state_dict(torch.load("updated_initial_weights.pth"))
        progress_bar = RichProgressBar()
        mem_cb = PeakMemCallback()
        trainer = pl.Trainer(
            max_epochs=epochs,
            enable_progress_bar=True,
            logger=False,
            callbacks=[progress_bar, mem_cb],
            enable_checkpointing=False
        )
        # === print RAM before training starts ===
        print(f"[RAM] Before iterating dataloader (main process only): {total_rss_mb():.1f} MB")

        _ = next(iter(train_loader))

        print(f"[RAM] After workers spawn (before epoch 0): {total_rss_mb():.1f} MB")

        try:
            import torch
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                used = (total - free) / (1024 ** 2)
                print(f"[VRAM] Before epoch 0: used {used:.1f} MB / total {total / (1024 ** 2):.1f} MB")
        except Exception:
            pass

        # Training
        start = time.time()
        trainer.fit(model, train_loader, val_loader)
        end = time.time()

        # Evaluating whole test fold
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for batch in val_loader:
                logits = model(batch)
                preds = logits.argmax(dim=1).cpu().numpy()
                labels = batch["label"].cpu().numpy()
                y_pred.extend(preds.tolist())
                y_true.extend(labels.tolist())

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        N = len(y_true)

        # Metrics of fold
        acc = accuracy_score(y_true, y_pred)
        prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        # F1 micro
        _, _, f1_micro, _ = precision_recall_fscore_support(
            y_true, y_pred, average="micro", zero_division=0
        )
        # CI 95% for accuracy of fold
        ci95_width = 1.96 * np.sqrt(acc * (1 - acc) / max(N, 1))

        # Confusion fold
        cm = confusion_matrix(y_true, y_pred, labels=list(range(17)))
        agg_cm += cm
        total_correct += np.trace(cm)
        total_test += cm.sum()

        # for global precision recall and F1-micro
        y_true_all.extend(y_true.tolist())
        y_pred_all.extend(y_pred.tolist())

        # saving confusion fold
        pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES) \
            .to_csv(os.path.join("confusions", f"confusion_{test_id}.csv"))

        save_confusion_heatmap(
            cm,
            os.path.join("confusions", f"confusion_{test_id}.png"),
            title=f"Confusion Matrix — Test {test_id}",
            class_names=CLASS_NAMES
        )

        # Logs of fold
        print(f"\nFold {test_id} — Accuracy: {acc*100:.2f}% ± {ci95_width*100:.2f}%")
        print(f"Precision (macro): {prec_m*100:.2f}% | Recall (macro): {rec_m*100:.2f}% "
              f"| F1 (macro): {f1_m*100:.2f}% | F1 (micro): {f1_micro*100:.2f}%")
        print(f"Time: {end - start:.2f}s | Peak RAM: {mem_cb.peak_cpu_mb:.1f} MB | "
              f"GPU Alloc: {mem_cb.peak_gpu_alloc_mb:.1f} MB | GPU Reserved: {mem_cb.peak_gpu_reserved_mb:.1f} MB | "
              f"Params: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

        # В CSV
        results.append({
            "Test Subject": test_id,
            "Accuracy": acc,
            "Accuracy (%)": round(acc * 100, 2),
            "CI 95% (± %)": round(ci95_width * 100, 2),
            "Precision (macro)": prec_m,
            "Recall (macro)": rec_m,
            "F1 (macro)": f1_m,
            "F1 (micro)": f1_micro,
            "Train Time (s)": round(end - start, 2),
            "Model Params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            "RAM Peak (MB)": round(mem_cb.peak_cpu_mb, 2),
            "GPU Allocated Peak (MB)": round(mem_cb.peak_gpu_alloc_mb, 2),
            "GPU Reserved Peak (MB)": round(mem_cb.peak_gpu_reserved_mb, 2),
        })
        pd.DataFrame(results).to_csv(df_path, index=False)

    # So now summary overall accuracy + CI по  for each test samples
    overall_acc = total_correct / max(total_test, 1)
    overall_ci95 = 1.96 * np.sqrt(overall_acc * (1 - overall_acc) / max(total_test, 1))

    #
    y_true_all = np.array(y_true_all)
    y_pred_all = np.array(y_pred_all)
    prec_all, rec_all, f1_macro_all, _ = precision_recall_fscore_support(
        y_true_all, y_pred_all, average="macro", zero_division=0
    )
    _, _, f1_micro_all, _ = precision_recall_fscore_support(
        y_true_all, y_pred_all, average="micro", zero_division=0
    )

    df = pd.DataFrame(results)
    df.loc[len(df)] = {
        "Test Subject": "Avg",
        "Accuracy": round(float(overall_acc), 6),
        "Accuracy (%)": round(float(overall_acc) * 100, 2),
        "CI 95% (± %)": round(overall_ci95 * 100, 2),
        "Precision (macro)": round(float(prec_all), 6),
        "Recall (macro)": round(float(rec_all), 6),
        "F1 (macro)": round(float(f1_macro_all), 6),
        "F1 (micro)": round(float(f1_micro_all), 6),
        "Train Time (s)": round(df["Train Time (s)"].sum(), 2),
        "Model Params": df["Model Params"].iloc[0] if not df.empty else 0,
        "RAM Peak (MB)": round(df["RAM Peak (MB)"].max(), 2) if not df.empty else 0.0,
        "GPU Allocated Peak (MB)": round(df["GPU Allocated Peak (MB)"].max(), 2) if not df.empty else 0.0,
        "GPU Reserved Peak (MB)": round(df["GPU Reserved Peak (MB)"].max(), 2) if not df.empty else 0.0,
    }
    df.to_csv(df_path, index=False)

    # General confusion
    pd.DataFrame(agg_cm, index=CLASS_NAMES, columns=CLASS_NAMES) \
        .to_csv(os.path.join("confusions", "landmarks_only_overall_confusion_all.csv"))

    save_confusion_heatmap(
        agg_cm,
        os.path.join("confusions", "confusion_all.png"),
        title="Confusion Matrix — ALL FOLDS",
        class_names=CLASS_NAMES
    )

    # Printing final
    total_time = time.time() - start_all
    print("\nFinal Results:")
    try:
        print(df.to_markdown(index=False))
    except Exception:
        print(df)
    print(f"\nOverall Accuracy: {overall_acc*100:.2f}% ± {overall_ci95*100:.2f}%")
    print(f"Overall Precision (macro): {prec_all*100:.2f}% | Recall (macro): {rec_all*100:.2f}% "
          f"| F1 (macro): {f1_macro_all*100:.2f}% | F1 (micro): {f1_micro_all*100:.2f}%")
    print(f"Total training time: {total_time:.2f} seconds")

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
