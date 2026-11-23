"""Plot classification accuracy as a function of SNR for a saved Model B (I/Q + SNR input).

Usage:
    python -m src.accuracy_vs_snr [model_path] [data_path]
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model

from src.dataset_tools import encode_labels, load_radioml_dataset_wsnr, normalize_energy


def accuracy_vs_snr(model_path="models/saved_model_with_snr.keras",
                    data_path="data/RML2016.10a_dict.pkl",
                    out_path="accuracy_vs_snr.png"):
    model = load_model(model_path)

    X, y_mod, y_snr = load_radioml_dataset_wsnr(data_path)
    # Same split as training (test_size=0.1, random_state=42, stratified by modulation)
    _, X_test, y_mod_train, y_mod_test, y_snr_train, y_snr_test = train_test_split(
        X, y_mod, y_snr, test_size=0.1, random_state=42, stratify=y_mod
    )

    X_test = normalize_energy(X_test)
    if X_test.ndim == 3:
        X_test = X_test[..., None]

    # Normalize SNR with the training range, as during training
    snr_min, snr_max = y_snr_train.min(), y_snr_train.max()
    snr_test_norm = (y_snr_test - snr_min) / (snr_max - snr_min)

    _, encoder = encode_labels(y_mod_train)
    y_true = encoder.transform(y_mod_test)
    y_pred = np.argmax(model.predict([X_test, snr_test_norm], verbose=0), axis=1)

    snrs = np.sort(np.unique(y_snr_test))
    acc = np.array([np.mean(y_pred[y_snr_test == s] == y_true[y_snr_test == s]) for s in snrs])

    print(f"Overall test accuracy: {np.mean(y_pred == y_true):.1%}")
    for s, a in zip(snrs, acc):
        print(f"SNR {s:+3d} dB: {a:.1%}")

    plt.figure(figsize=(8, 5))
    plt.plot(snrs, acc * 100, "o-", linewidth=2)
    plt.axhline(100 / len(encoder.classes_), color="gray", linestyle=":", label="chance (1/11)")
    plt.xlabel("SNR [dB]")
    plt.ylabel("Test accuracy [%]")
    plt.title("Modulation classification accuracy vs SNR")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    accuracy_vs_snr(*sys.argv[1:])
