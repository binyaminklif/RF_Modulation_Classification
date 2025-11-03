import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder


def load_radioml_dataset(path):

    with open(path, 'rb') as f:
        data = pickle.load(f, encoding='latin1')

    X, y = [], []
    for (mod, snr), samples in data.items():
        for sample in samples:
            X.append(sample)
            y.append(mod)

    X = np.array(X)
    y = np.array(y)
    print(f"Loaded dataset: X={X.shape}, y={y.shape}, unique mods={len(np.unique(y))}")
    return X, y

def load_radioml_dataset_wsnr(path):

    with open(path, 'rb') as f:
        data = pickle.load(f, encoding='latin1')

    X, y1, y2 = [], [], []
    for (mod, snr), samples in data.items():
        for sample in samples:
            X.append(sample)
            y1.append(mod)
            y2.append(snr)

    X = np.array(X)
    y1 = np.array(y1)
    y2 = np.array(y2)

    print(f"Loaded dataset: X={X.shape}, y1={y1.shape}, y2={y2.shape}, unique mods={len(np.unique(y1))}")
    return X, y1, y2

def normalize_energy(X):
    """Normalize each sample so that the total energy is 1."""
    X_norm = np.zeros_like(X)
    for i in range(X.shape[0]):
        energy = np.sqrt(np.sum(X[i]**2))
        X_norm[i] = X[i] / (energy + 1e-8)
    return X_norm

def encode_labels(y):
    """Encode string labels (modulation types) to integers."""
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    return y_encoded, encoder


def normalize_snr(y_snr):
    """Normalize SNR values to [0, 1] range."""
    snr_min = y_snr.min()
    snr_max = y_snr.max()
    y_snr_norm = (y_snr - snr_min) / (snr_max - snr_min)
    return y_snr_norm, snr_min, snr_max



def plot_samples_by_class(X, y, label_encoder, class_name: str, n: int = 3):
    """
    מצייר n מופעים של class_name מהנתונים X עם תוויות y המקודדות.

    X: numpy array של דוגמאות (נניח צורתו [N, 2, 128])
    y: מערך של תוויות מקודדות
    label_encoder: האובייקט LabelEncoder שממנו נוכל להמיר שמות למחלקות מקודדות
    class_name: שם המחלקה הרצויה (למשל 'QAM16')
    n: מספר מופעים להצגה
    """

    # קידוד מספרי של המחלקה
    class_idx = label_encoder.transform([class_name])[0]

    # מסנן את כל הדוגמאות מהסוג הרצוי
    indices = np.where(y == class_idx)[0]

    if len(indices) == 0:
        print(f"לא נמצאו דוגמאות מהסוג: {class_name}")
        return

    # מגביל ל-n מופעים
    indices = indices[:n]

    # ציור
    plt.figure(figsize=(15, 3 * n))
    for i, idx in enumerate(indices):
        signal = X[idx]
        plt.subplot(n, 1, i + 1)
        plt.plot(signal[0], label='I')
        plt.plot(signal[1], label='Q')
        plt.title(f"{class_name} - Example {i + 1}")
        plt.xlabel("Sample Index")
        plt.ylabel("Amplitude")
        plt.legend()
        plt.grid(True)

    plt.tight_layout()
    plt.show()

