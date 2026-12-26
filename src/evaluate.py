import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, ConfusionMatrixDisplay)

from config import *

data = np.load(DATA_DIR / "eyes_64.npz")
model = keras.models.load_model(MODEL_PATH)

for name in ["train", "val", "test"]:
    loss, acc = model.evaluate(data[f"X_{name}"], data[f"y_{name}"], verbose=0)
    print(f"{name}: loss={loss:.4f} accuracy={acc:.4f}")

y_true = data["y_test"]
y_pred = (model.predict(data["X_test"], verbose=0) > 0.5).astype(int).ravel()

print("\nTest accuracy :", round(accuracy_score(y_true, y_pred), 4))
print("Test precision:", round(precision_score(y_true, y_pred), 4))
print("Test recall   :", round(recall_score(y_true, y_pred), 4))
print("Test F1-score :", round(f1_score(y_true, y_pred), 4))
print("\n", classification_report(y_true, y_pred, target_names=["closed", "open"]))

cm = confusion_matrix(y_true, y_pred)
print(cm)
ConfusionMatrixDisplay(cm, display_labels=["closed", "open"]).plot(cmap="Blues")
plt.savefig(REPORTS_DIR / "confusion_matrix.png")
plt.close()
