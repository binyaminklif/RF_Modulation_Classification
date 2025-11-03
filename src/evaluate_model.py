from dataset_tools import load_radioml_dataset, normalize_energy, encode_labels
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

model = load_model("my_model.keras")
X, y = load_radioml_dataset("data/RML2016.10a_dict.pkl")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42, stratify=y
)
X_norm_test = normalize_energy(X_test)
y_encoded_test = encode_labels(y_test)

loss, accuracy = model.evaluate(X_norm_test, y_encoded_test)
print("Loss: ", loss)
print("Accuracy: ", accuracy)

y_pred = model.predict(X_norm_test)
y_pred_classes = np.argmax(y_pred, axis=1)

cm = confusion_matrix(y_encoded_test, y_pred_classes)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()


