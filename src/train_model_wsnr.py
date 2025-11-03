
from src.dataset_tools import (
    load_radioml_dataset_wsnr,
    normalize_energy,
    normalize_snr,
    encode_labels
)
from sklearn.model_selection import train_test_split
from src.model import create_model_with_snr

def train_model_wsnr(path="data/RML2016.10a_dict.pkl", num_classes=11, epochs=100, batch_size=64, learn_rate= 0.001):
    """
    Trains a modulation classification model using spectrum and SNR inputs.

    Returns:
        model: Trained Keras model
        encoder: LabelEncoder instance (for decoding predictions)
    """
    # Load dataset
    X, y_mod, y_snr = load_radioml_dataset_wsnr(path)

    # Split into train/test
    X_train, X_test, y_mod_train, y_mod_test, y_snr_train, y_snr_test = train_test_split(
        X, y_mod, y_snr, test_size=0.1, random_state=42, stratify=y_mod
    )

    # Normalize
    X_train = normalize_energy(X_train)
    y_snr_train_norm, snr_min, snr_max = normalize_snr(y_snr_train)

    # Encode labels
    y_train_encoded, encoder = encode_labels(y_mod_train)

    # Add channel dimension if needed
    if X_train.ndim == 3:
        X_train = X_train[..., None]  # shape: (N, 2, 128, 1)

    # Create and train model
    model = create_model_with_snr(input_shape=X_train.shape[1:], num_classes=num_classes, learn_rate=learn_rate)
    model.fit([X_train, y_snr_train_norm], y_train_encoded, epochs=epochs, batch_size=batch_size)

    return model, encoder
