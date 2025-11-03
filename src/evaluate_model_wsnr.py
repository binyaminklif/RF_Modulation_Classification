
from src.dataset_tools import (
    load_radioml_dataset_wsnr,
    normalize_energy,
    normalize_snr,
    encode_labels
)
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

def evaluate_model_wsnr(model_path="my_model.keras", data_path="data/RML2016.10a_dict.pkl"):
    """
    Loads a trained model and evaluates it on the test set using spectrum and SNR as input.
    Displays confusion matrix and prints accuracy.
    """
    # Load model
    model = load_model(model_path)

    # Load and split dataset
    X, y_mod, y_snr = load_radioml_dataset_wsnr(data_path)
    X_train, X_test, y_mod_train, y_mod_test, y_snr_train, y_snr_test = train_test_split(
        X, y_mod, y_snr, test_size=0.1, random_state=42, stratify=y_mod
    )

    # Normalize data
    X_test = normalize_energy(X_test)
    y_snr_test_norm, _, _ = normalize_snr(y_snr_test)
    y_test_encoded, encoder = encode_labels(y_mod_test)

    # Ensure proper input shape
    if X_test.ndim == 3:
        X_test = X_test[..., None]

    # Evaluate
    loss, accuracy = model.evaluate([X_test, y_snr_test_norm], y_test_encoded, verbose=0)
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.2%}")

    # Predict
    y_pred = model.predict([X_test, y_snr_test_norm])
    y_pred_classes = np.argmax(y_pred, axis=1)

    # Confusion matrix
    cm = confusion_matrix(y_test_encoded, y_pred_classes)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show()
