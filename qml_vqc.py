# requirement install
#!pip install pennylane scikit-learn matplotlib numpy
"""
Variational Quantum Classifier (VQC) on the Iris dataset (binary version)
=========================================================================
QML method : Variational Quantum Classifier (parameterised quantum circuit
             trained with a classical optimiser - a hybrid quantum-classical model)
Dataset    : Iris, classes Setosa (0) vs Versicolor (1), all 4 features
Framework  : PennyLane

Install:  pip install pennylane scikit-learn matplotlib numpy
Run    :  python qml_vqc_iris.py
"""

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

np.random.seed(42)
pnp.random.seed(42)

# ----------------------------------------------------------------------
# 1. DATA: Iris, keep only 2 classes, scale features to [0, pi]
# ----------------------------------------------------------------------
X, y = load_iris(return_X_y=True)
mask = y < 2                       # Setosa and Versicolor only
X, y = X[mask], y[mask]

X = MinMaxScaler(feature_range=(0, np.pi)).fit_transform(X)   # angles for encoding
y_pm = 2 * y - 1                   # labels {0,1} -> {-1,+1} to match <Z> range

X_train, X_test, y_train, y_test = train_test_split(
    X, y_pm, test_size=0.25, random_state=42, stratify=y_pm
)

# ----------------------------------------------------------------------
# 2. QUANTUM CIRCUIT
#    - Angle embedding : encode 4 classical features into 4 qubits
#    - StronglyEntanglingLayers : trainable rotations + CNOT entanglement
#    - Measurement : expectation value <Z> of qubit 0  (output in [-1, 1])
# ----------------------------------------------------------------------
n_qubits = 4
n_layers = 2
dev = qml.device("default.qubit", wires=n_qubits)


@qml.qnode(dev)
def circuit(weights, x):
    qml.AngleEmbedding(x, wires=range(n_qubits), rotation="Y")
    qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
    return qml.expval(qml.PauliZ(0))


def classifier(weights, bias, x):
    return circuit(weights, x) + bias


def predict(weights, bias, X):
    return np.array([np.sign(classifier(weights, bias, x)) for x in X])


# ----------------------------------------------------------------------
# 3. LOSS (mean squared error) AND TRAINING
# ----------------------------------------------------------------------
def cost(weights, bias, X, y):
    preds = pnp.stack([classifier(weights, bias, x) for x in X])
    return pnp.mean((preds - y) ** 2)


weights = pnp.array(
    0.01 * np.random.randn(n_layers, n_qubits, 3), requires_grad=True
)
bias = pnp.array(0.0, requires_grad=True)

opt = qml.AdamOptimizer(stepsize=0.1)
epochs = 25
batch_size = 15

loss_history, train_acc_history = [], []

print("Training the Variational Quantum Classifier...")
for epoch in range(epochs):
    idx = np.random.permutation(len(X_train))
    for start in range(0, len(X_train), batch_size):
        b = idx[start:start + batch_size]
        Xb, yb = pnp.array(X_train[b], requires_grad=False), pnp.array(y_train[b], requires_grad=False)
        weights, bias = opt.step(lambda w, bi: cost(w, bi, Xb, yb), weights, bias)

    loss = float(cost(weights, bias, pnp.array(X_train), pnp.array(y_train)))
    acc = accuracy_score(y_train, predict(weights, bias, X_train))
    loss_history.append(loss)
    train_acc_history.append(acc)
    print(f"Epoch {epoch + 1:2d} | loss = {loss:.4f} | train acc = {acc:.2%}")

# ----------------------------------------------------------------------
# 4. EVALUATION
# ----------------------------------------------------------------------
y_pred = predict(weights, bias, X_test)
test_acc = accuracy_score(y_test, y_pred)
print(f"\nTest accuracy: {test_acc:.2%}")
print("Confusion matrix (rows = true, cols = predicted; order = [-1, +1]):")
print(confusion_matrix(y_test, y_pred, labels=[-1, 1]))

# ----------------------------------------------------------------------
# 5. VISUALISATION: circuit diagram and training curves
# ----------------------------------------------------------------------
print("\nCircuit diagram:")
print(qml.draw(circuit)(weights, X_train[0]))

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(loss_history, marker="o")
ax[0].set_title("Training loss")
ax[0].set_xlabel("Epoch")
ax[0].set_ylabel("MSE loss")
ax[1].plot(train_acc_history, marker="o", color="green")
ax[1].set_title("Training accuracy")
ax[1].set_xlabel("Epoch")
ax[1].set_ylabel("Accuracy")
plt.tight_layout()
plt.savefig("vqc_training_curves.png", dpi=150)
print("Saved plot: vqc_training_curves.png")
