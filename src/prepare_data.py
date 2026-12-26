import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit

from config import *


def build_table():
    records = []
    for label, folder in [(CLOSED_LABEL, CLOSED_DIR), (OPEN_LABEL, OPEN_DIR)]:
        for path in folder.glob("*.png"):
            records.append({"path": str(path), "label": label, "subject": path.name.split("_")[0]})
    return pd.DataFrame(records)


def explore(df):
    print(df["label"].value_counts().rename({0: "closed", 1: "open"}))
    print("Subjects:", df["subject"].nunique())
    df["label"].map({0: "closed", 1: "open"}).value_counts().plot(kind="bar", color=["orange", "steelblue"])
    plt.title("Class distribution (full dataset)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "class_distribution.png")
    plt.close()

    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    for row, (label, name) in enumerate([(OPEN_LABEL, "open"), (CLOSED_LABEL, "closed")]):
        for col, path in enumerate(df[df["label"] == label].sample(5, random_state=SEED)["path"]):
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            axes[row, col].imshow(img, cmap="gray")
            axes[row, col].set_title(f"{name} {img.shape}")
            axes[row, col].axis("off")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "sample_images.png")
    plt.close()


def balanced_subset(df):
    parts = [df[df["label"] == l].sample(SAMPLES_PER_CLASS, random_state=SEED) for l in (CLOSED_LABEL, OPEN_LABEL)]
    return pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)


def load_images(paths):
    images = np.zeros((len(paths), IMG_SIZE, IMG_SIZE, 1), dtype="float32")
    for i, path in enumerate(paths):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        images[i, :, :, 0] = img / 255.0
    return images


def split_by_subject(df):
    outer = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    train_val_idx, test_idx = next(outer.split(df, groups=df["subject"]))
    train_val, test = df.iloc[train_val_idx], df.iloc[test_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=SEED)
    train_idx, val_idx = next(inner.split(train_val, groups=train_val["subject"]))
    return train_val.iloc[train_idx], train_val.iloc[val_idx], test


if __name__ == "__main__":
    full = build_table()
    explore(full)
    subset = balanced_subset(full)
    print("Subset:", subset["label"].value_counts().to_dict())

    train, val, test = split_by_subject(subset)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        print(name, len(part), "subjects:", part["subject"].nunique(), "label counts:", part["label"].value_counts().to_dict())
    assert not set(train.subject) & set(val.subject)
    assert not set(train.subject) & set(test.subject)
    assert not set(val.subject) & set(test.subject)

    np.savez_compressed(
        DATA_DIR / "eyes_64.npz",
        X_train=load_images(train["path"].tolist()), y_train=train["label"].values,
        X_val=load_images(val["path"].tolist()), y_val=val["label"].values,
        X_test=load_images(test["path"].tolist()), y_test=test["label"].values,
    )
    subset.to_csv(DATA_DIR / "subset_20k.csv", index=False)
    print("Saved data/eyes_64.npz")
