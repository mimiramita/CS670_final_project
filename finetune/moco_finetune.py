import random
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import timm
from PIL import Image
from torchvision import transforms
import json
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
import argparse

IMAGE_SIZE = 224
seed = 42
use_fraction = None
eval_batch_size = 64
workers = 4
c_grid = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]

train_batch_size = 32
epochs = 10
learning_rate = 2e-5
weight_decay = 0.01

# Image root. CSV paths (e.g. "train/pitting/xxx.jpg", "validation/...") are relative to this.
root = Path("/scratch4/workspace/rdhamrongsir_umass_edu-project1/CS670/data")

output_dir = None

moco_checkpoint = Path("/scratch4/workspace/rdhamrongsir_umass_edu-project1/CS670/checkpoints/vit-b-300ep.pth.tar")

moco_mean = (0.485, 0.456, 0.406)
moco_std = (0.229, 0.224, 0.225)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--use_fraction',
        required=True,
        type=float
    )
    # directory containing train.csv, val.csv, test.csv
    parser.add_argument(
        '--split_dir',
        default='../split',
        type=str
    )
    # seed for choosing the training subset (and model init)
    parser.add_argument(
        '--seed',
        default=42,
        type=int
    )
    return parser.parse_args()

def load_split_csvs(split_dir):
    """Load the fixed train/val/test split. Each CSV has columns: path, label."""
    split_dir = Path(split_dir)
    train_df = pd.read_csv(split_dir / "train.csv")
    val_df = pd.read_csv(split_dir / "val.csv")
    test_df = pd.read_csv(split_dir / "test.csv")

    # Class order: sorted names (identical to what ImageFolder would produce)
    class_names = sorted(
        set(train_df["label"]) | set(val_df["label"]) | set(test_df["label"])
    )
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    # Sanity checks: no image appears in more than one split
    s_train, s_val, s_test = (set(d["path"]) for d in (train_df, val_df, test_df))
    if (s_train & s_val) or (s_train & s_test) or (s_val & s_test):
        raise ValueError("Train/val/test CSVs overlap.")

    return train_df, val_df, test_df, class_names, class_to_idx

def stratified_subsample(df, fraction, seed):
    """Per-class subsample keeping at least one image per class."""
    parts = []
    for _, g in df.groupby("label"):
        n = max(1, int(round(fraction * len(g))))
        parts.append(g.sample(n=n, random_state=seed))
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)

def main():
    args = parse_arguments()
    print(f'USE_FRACTION:            {args.use_fraction}', flush=True)
    print('\n', flush=True)

    global use_fraction
    global output_dir
    global seed

    use_fraction = args.use_fraction
    seed = args.seed
    output_dir = Path(f"results_{use_fraction}_seed{seed}")

    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df, val_df, test_df, class_names, class_to_idx = load_split_csvs(args.split_dir)

    # Development pool = train.csv + val.csv (~85% of the data). test.csv (~15%) is held out
    # and identical for every run. use_fraction subsamples the POOL (per class), and that
    # subset is the only labeled data a run sees. No validation set is used: training runs
    # for a fixed number of epochs and the LAST epoch is evaluated on the test set.
    pool_df = pd.concat([train_df, val_df], ignore_index=True)
    if use_fraction < 1.0:
        train_df = stratified_subsample(pool_df, use_fraction, seed)
    else:
        train_df = pool_df

    print(f"Pool: {len(pool_df)} | Train subset: {len(train_df)} | Test: {len(test_df)}", flush=True)

    settings = {
        "use_fraction": use_fraction,
        "seed": seed,
        "num_pool": len(pool_df),
        "num_train": len(train_df),
        "num_val": 0,
        "num_test": len(test_df),
    }

    split = {
        "class_to_idx": class_to_idx,
        "settings": settings,
        "train_paths": train_df["path"].tolist(),
        "validation_paths": [],
        "test_paths": test_df["path"].tolist(),
    }

    with open(output_dir / "shared_splits.json", "w") as f:
        json.dump(split, f, indent=4)

    set_seed(seed)

    mean, std = moco_mean, moco_std

    model = load_moco_model(moco_checkpoint, num_classes=len(class_names))

    run_finetune(
        "finetune_moco", model, mean, std,
        train_df, test_df, class_to_idx, class_names, device, output_dir,
    )
    del model

def load_moco_model(checkpoint_path, num_classes):
    model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=num_classes)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    prefix = "module.base_encoder."
    state_dict = {
        k[len(prefix):]: v
        for k, v in checkpoint["state_dict"].items()
        if k.startswith(prefix) and not k.startswith(prefix + "head")
    }

    result = model.load_state_dict(state_dict, strict=False)
    print(f"Missing keys:    {result.missing_keys}", flush=True)
    print(f"Unexpected keys: {result.unexpected_keys}", flush=True)

    unexpected_missing = [k for k in result.missing_keys if not k.startswith("head.")]
    if unexpected_missing or result.unexpected_keys:
        raise RuntimeError("MoCo weights did not load cleanly; check the key names above.")

    return model

def run_finetune(name, model, mean, std, train_df, test_df,
                 class_to_idx, class_names, device, output_dir):

    transform = evaluation_transform(mean, std)

    train_dataset = CSVImageDataset(root, train_df, class_to_idx, transform)
    test_dataset = CSVImageDataset(root, test_df, class_to_idx, transform)

    pin = device.type == "cuda"
    use_amp = device.type == "cuda"

    train_loader = create_loader(
        train_dataset, train_batch_size, True, workers, pin,
    )
    test_loader = create_loader(
        test_dataset, eval_batch_size, False, workers, pin,
    )

    model = model.to(device)

    for parameter in model.parameters():
        parameter.requires_grad = True

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    criterion = torch.nn.CrossEntropyLoss()

    # No validation set: train for a fixed number of epochs and evaluate the LAST epoch.

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total_seen = 0.0, 0

        for images, y, _ in train_loader:
            images = images.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                logits = model(images)

            loss = criterion(logits.float(), y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * y.size(0)
            total_seen += y.size(0)

        print(
            f"  Epoch {epoch:>2}/{epochs} | Train loss: {total_loss / total_seen:.4f}",
            flush=True,
        )

    test_pred, test_y = predict(model, test_loader, device, use_amp)

    metrics = calculate_metrics(
        test_y.tolist(), test_pred.tolist(), class_names
    )

    metrics["final_epoch"] = epochs
    metrics["final_train_loss"] = float(total_loss / total_seen)

    save_metrics(name, metrics, output_dir)

    return metrics

@torch.no_grad()
def predict(model, loader, device, use_amp):
    model.eval()

    preds, labels = [], []

    for images, y, _ in loader:
        images = images.to(device, non_blocking=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):
            logits = model(images)

        preds.append(logits.argmax(dim=1).cpu())
        labels.append(y)

    return torch.cat(preds).numpy(), torch.cat(labels).numpy()

def evaluation_transform(mean, std):
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

class CSVImageDataset(Dataset):
    """Image dataset defined by a dataframe with columns `path` (relative to root) and `label`."""

    def __init__(self, root, df, class_to_idx, transform):
        self.root = Path(root)
        self.paths = df["path"].tolist()
        self.targets = [class_to_idx[l] for l in df["label"]]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = Image.open(self.root / self.paths[index]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.targets[index], index

def create_loader(dataset, batch_size=4, shuffle=False,
                  workers=4, pin_memory=False):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

@torch.no_grad()
def extract_features(backbone, loader, device, use_amp):
    backbone.eval()

    features, labels = [], []

    for images, y, _ in loader:
        images = images.to(device, non_blocking=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):
            cls = backbone.forward_features(images)[:, 0]

        features.append(cls.float().cpu())
        labels.append(y)

    return torch.cat(features).numpy(), torch.cat(labels).numpy()

def fit_logistic_probe(train_x, train_y, test_x, test_y,
                       class_names, c_grid, seed):
    """Pick C by k-fold cross-validation INSIDE the training subset (no validation set),
    then fit on the whole subset and evaluate once on the test set.
    The scaler is part of the pipeline, so it is refit within each CV fold."""

    # With very small fractions some classes have only a few images, so cap the folds.
    min_class_count = int(np.bincount(train_y).min())
    n_splits = min(5, min_class_count)

    def make_model(c):
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=c, max_iter=5000, random_state=seed),
        )

    best_cv_f1 = -1.0
    best_c = None

    if n_splits >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for c in c_grid:
            cv_pred = cross_val_predict(make_model(c), train_x, train_y, cv=cv)
            cv_accuracy = accuracy_score(train_y, cv_pred)
            cv_macro_f1 = f1_score(train_y, cv_pred, average="macro", zero_division=0)

            print(
                f"  C={c:<8g} | CV accuracy: {cv_accuracy:.4f} | "
                f"CV macro-F1: {cv_macro_f1:.4f}  ({n_splits}-fold)",
                flush=True,
            )

            if cv_macro_f1 > best_cv_f1:
                best_cv_f1 = cv_macro_f1
                best_c = c
    else:
        # Not enough images per class to cross-validate: use a fixed default.
        best_c = 1.0
        print("  Too few images per class for CV; using C=1.0", flush=True)

    final_model = make_model(best_c)
    final_model.fit(train_x, train_y)

    test_pred = final_model.predict(test_x)

    metrics = calculate_metrics(
        test_y.tolist(), test_pred.tolist(), class_names
    )

    metrics["selected_C"] = best_c
    metrics["cv_macro_f1"] = float(best_cv_f1) if best_cv_f1 >= 0 else None
    metrics["cv_folds"] = n_splits if n_splits >= 2 else 0

    return metrics

def calculate_metrics(y_true, y_pred, class_names):

    labels = list(range(len(class_names)))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=labels
        ).tolist(),
    }

def save_metrics(name, result, output_dir):
    path = output_dir / f"{name}_test_metrics.json"

    with open(path, "w") as f:
        json.dump(result, f, indent=4)

    print(f"\n{name} TEST RESULTS")
    print("------------------------------")
    print(f"Accuracy:    {result['accuracy']:.4f}")
    print(f"Macro F1:    {result['macro_f1']:.4f}")
    print(f"Weighted F1: {result['weighted_f1']:.4f}")
    if "selected_C" in result:
        print(f"Selected C:  {result['selected_C']}")
    if "final_epoch" in result:
        print(f"Epochs:      {result['final_epoch']} (last epoch evaluated)")

    print("\nConfusion matrix:")
    print(np.asarray(result["confusion_matrix"]))

if __name__ == '__main__':
    main()
