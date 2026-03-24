import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# === Step 1: Dataset loading and resizing ===
dataset_path = r"C:\Users\suhaib\Downloads\imm"  # NOTE: use raw string (r"...") for Windows path
image_size = (64, 64)

X = []
y = []
class_names = sorted(os.listdir(dataset_path))  # class labels = folder names

for label, class_folder in enumerate(class_names):
    class_folder_path = os.path.join(dataset_path, class_folder)
    if not os.path.isdir(class_folder_path):
        continue
    for filename in os.listdir(class_folder_path):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            file_path = os.path.join(class_folder_path, filename)
            try:
                img = Image.open(file_path).convert("L").resize(image_size)
                img_array = np.array(img).flatten()
                X.append(img_array)
                y.append(label)
            except Exception as e:
                print(f"Error loading image {file_path}: {e}")

X = np.array(X)
y = np.array(y)

# === Step 2: Preprocessing ===
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

print(f"Loaded {len(X)} images from {len(class_names)} classes.")
print(f"Each image was resized to {image_size} and flattened to {X.shape[1]} features.")

# === Step 3: Naive Bayes ===
nb_model = GaussianNB()
nb_model.fit(X_train, y_train)
nb_pred = nb_model.predict(X_test)

print("\n=== Naive Bayes Classifier Results ===")
print("Confusion Matrix:")
print(confusion_matrix(y_test, nb_pred))
print("\nClassification Report:")
print(classification_report(y_test, nb_pred, target_names=class_names))
print("Accuracy: {:.2f}%".format(accuracy_score(y_test, nb_pred) * 100))

# === Step 4: Decision Tree ===
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)

print("\n=== Decision Tree Classifier Results ===")
print("Confusion Matrix:")
print(confusion_matrix(y_test, dt_pred))
print("\nClassification Report:")
print(classification_report(y_test, dt_pred, target_names=class_names))
print("Accuracy: {:.2f}%".format(accuracy_score(y_test, dt_pred) * 100))

# === Visualize Decision Tree ===
plt.figure(figsize=(20, 10))
plot_tree(dt_model,
          filled=True,
          class_names=class_names,
          feature_names=[f"pixel_{i}" for i in range(X.shape[1])],
          max_depth=2,  
          fontsize=10)
plt.title("Decision Tree (max depth = 2)", fontsize=16)
plt.tight_layout()
plt.show()

# === Step 5: MLP (Neural Network) ===
mlp_model = MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=42)
mlp_model.fit(X_train, y_train)
mlp_pred = mlp_model.predict(X_test)

print("\n=== MLP Classifier (Neural Network) Results ===")
print("Confusion Matrix:")
print(confusion_matrix(y_test, mlp_pred))
print("\nClassification Report:")
print(classification_report(y_test, mlp_pred, target_names=class_names))
print("Accuracy: {:.2f}%".format(accuracy_score(y_test, mlp_pred) * 100))