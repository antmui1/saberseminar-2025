"""Training and scoring shared by the pitch and plate-appearance experiments."""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset

from .pitch_models import HierarchicalLSTM


def estimate(output, task):
    if task == "classification":
        return output.softmax(dim=1)[:, 1]
    values = output.flatten()
    return values.sigmoid() if task == "binary" else values


@torch.inference_mode()
def predict(model, batches, task):
    model.eval()
    device = next(model.parameters()).device
    predictions = []
    for inputs in batches:
        output = model(*(x.to(device) for x in inputs))
        predictions.append(estimate(output, task).cpu().numpy())
    return np.concatenate(predictions) if predictions else np.empty(0, dtype=np.float32)


def fit_model(
    model,
    dataset,
    *,
    name,
    task,
    run_dir,
    device,
    epochs,
    batch_size,
    val_fraction=0.2,
    seed=173,
    groups=None,
    collate=None,
    select_auc=False,
):
    """Save the selected validation checkpoint, restore it, and write epoch metrics."""
    rows = np.arange(len(dataset))
    if len(rows) < 2:
        raise ValueError(
            f"{name} requires at least two eligible pitches. Expand the training dates."
        )
    if groups is None:
        train, val = train_test_split(rows, test_size=val_fraction, random_state=seed)
    else:
        if np.unique(groups).size < 2:
            raise ValueError(
                f"{name} requires pitches from multiple plate appearances."
            )
        split = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
        train, val = next(split.split(rows, groups=groups))
    train_loader = DataLoader(
        Subset(dataset, train),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=collate,
    )
    val_loader = DataLoader(
        Subset(dataset, val), batch_size=batch_size, collate_fn=collate
    )
    model.to(device)
    criterion = {
        "regression": nn.MSELoss(),
        "binary": nn.BCEWithLogitsLoss(),
        "classification": nn.CrossEntropyLoss(),
    }[task]
    hierarchical = isinstance(model, HierarchicalLSTM)
    if hierarchical:
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.5, patience=2
        )
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    accumulation = 4 if hierarchical else 1
    best = -np.inf
    history = []
    checkpoint = run_dir / f"{name}.pth"
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()
        for i, (*inputs, target) in enumerate(train_loader):
            target = target.to(device)
            output = model(*(x.to(device) for x in inputs))
            loss = criterion(
                output if task == "classification" else output.flatten(), target
            )
            # Scale the last (possibly short) accumulation window by its actual length.
            window = min(
                accumulation, len(train_loader) - (i // accumulation) * accumulation
            )
            (loss / window).backward()
            if (i + 1) % accumulation == 0 or i + 1 == len(train_loader):
                optimizer.step()
                optimizer.zero_grad()
            train_loss += loss.item() * len(target)

        model.eval()
        val_loss = 0.0
        actual, predicted = [], []
        with torch.inference_mode():
            for *inputs, target in val_loader:
                output = model(*(x.to(device) for x in inputs))
                loss = criterion(
                    output if task == "classification" else output.flatten(),
                    target.to(device),
                )
                val_loss += loss.item() * len(target)
                actual.append(target.numpy())
                predicted.append(estimate(output, task).cpu().numpy())
        actual, predicted = np.concatenate(actual), np.concatenate(predicted)
        val_loss /= len(val)
        record = {
            "epoch": epoch,
            "train_n": len(train),
            "val_n": len(val),
            "train_loss": train_loss / len(train),
            "val_loss": val_loss,
        }
        if task == "regression":
            record.update(
                rmse=np.sqrt(val_loss),
                mae=mean_absolute_error(actual, predicted),
                r2=r2_score(actual, predicted) if len(val) > 1 else np.nan,
            )
        else:
            auc = (
                roc_auc_score(actual, predicted)
                if np.unique(actual).size == 2
                else np.nan
            )
            record.update(roc_auc=auc, accuracy=accuracy_score(actual, predicted > 0.5))
        history.append(record)
        score = record["roc_auc"] if select_auc else -val_loss
        if not np.isfinite(score):
            raise ValueError(
                f"{name} has no finite validation selection metric. Check inputs and dates."
            )
        if score > best:
            best, best_epoch = score, epoch
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(model.state_dict(), temporary)
            temporary.replace(checkpoint)
        print(f"{name} | epoch {epoch}/{epochs} | validation loss {val_loss:.4f}")
        if hierarchical:
            scheduler.step(val_loss)
            if epoch - best_epoch >= 5:
                break
    metrics = pd.DataFrame(history)
    metrics["selected"] = metrics.epoch.eq(best_epoch)
    metrics.to_csv(run_dir / f"{name}_metrics.csv", index=False)
    model.load_state_dict(
        torch.load(checkpoint, map_location=device, weights_only=True)
    )
    model.eval()
    return metrics
