
from dataset_tools import load_radioml_dataset, normalize_energy, encode_labels
from sklearn.model_selection import train_test_split
from src.dataset_tools import encode_labels
from src.model import create_model

X, y = load_radioml_dataset("data/RML2016.10a_dict.pkl")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train_norm = normalize_energy(X_train)
y_train_encoded, encoder = encode_labels(y_train)
model = create_model((2, 128, 1), 11)
model.fit(X_train_norm, y_train_encoded, epochs=15, batch_size=64)


