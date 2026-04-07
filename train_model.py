"""
train_model.py – Train a CNN on the MNIST dataset and save the model.
Run this once before using air_draw.py.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import os

print("=" * 60)
print("  MNIST Digit Classifier – Training")
print("=" * 60)
print(f"TensorFlow version: {tf.__version__}")

# ── 1. Load & preprocess MNIST ─────────────────────────────────────────────
print("\n[1/4] Loading MNIST dataset...")
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Reshape to (N, 28, 28, 1) and normalize to [0, 1]
x_train = x_train.astype("float32").reshape(-1, 28, 28, 1) / 255.0
x_test  = x_test.astype("float32").reshape(-1, 28, 28, 1)  / 255.0

print(f"    Training samples : {len(x_train)}")
print(f"    Test samples     : {len(x_test)}")

# ── 2. Build the CNN model ─────────────────────────────────────────────────
print("\n[2/4] Building CNN model...")
model = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),

    # Block 1
    layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Block 2
    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Classifier head
    layers.Flatten(),
    layers.Dense(256, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(10, activation="softmax"),
], name="mnist_cnn")

model.summary()

# ── 3. Compile & train ─────────────────────────────────────────────────────
print("\n[3/4] Compiling and training...")

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks = [
    keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2, verbose=1),
]

history = model.fit(
    x_train, y_train,
    epochs=3,
    batch_size=128,
    validation_split=0.1,
    callbacks=callbacks,
    verbose=1,
)

# ── 4. Evaluate & save ─────────────────────────────────────────────────────
print("\n[4/4] Evaluating on test set...")
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\n  ✓ Test accuracy : {test_acc * 100:.2f}%")
print(f"  ✓ Test loss     : {test_loss:.4f}")

if test_acc < 0.90:
    print("  ⚠ Accuracy below 90% – consider training more epochs.")
else:
    print("  ✓ Accuracy goal (≥ 90%) achieved!")

# Save as both legacy .h5 and native SavedModel format
MODEL_PATH = os.path.join(os.path.dirname(__file__), "mnist_model.h5")
model.save(MODEL_PATH)
print(f"\n  Model saved → {MODEL_PATH}")

# ── 5. Plot training history ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("MNIST CNN Training History", fontsize=14, fontweight="bold")

epochs_range = range(1, len(history.history["accuracy"]) + 1)

axes[0].plot(epochs_range, history.history["accuracy"],     label="Train", color="#4FC3F7", linewidth=2)
axes[0].plot(epochs_range, history.history["val_accuracy"], label="Val",   color="#81C784", linewidth=2)
axes[0].set_title("Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(epochs_range, history.history["loss"],     label="Train", color="#EF9A9A", linewidth=2)
axes[1].plot(epochs_range, history.history["val_loss"], label="Val",   color="#FFCC02", linewidth=2)
axes[1].set_title("Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plot_path = os.path.join(os.path.dirname(__file__), "training_history.png")
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
print(f"  Training plot saved → {plot_path}")
plt.show()

print("\n  ✅ Done! Now run: python air_draw.py")
