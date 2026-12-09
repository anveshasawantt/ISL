
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical
from utils import normalize_seq

KP_DIR = "keypoints_hands"
MODEL_DIR = "models"
SEQ_LEN = 30

if not os.path.isdir(KP_DIR):
    raise FileNotFoundError(
        "Keypoints folder not found. Run 1_extract_keypoints.py first."
    )

X, y = [], []
labels = []

for sign in sorted(os.listdir(KP_DIR)):
    sign_path = os.path.join(KP_DIR, sign)

    if not os.path.isdir(sign_path):
        continue

    files = sorted(
        f for f in os.listdir(sign_path)
        if f.lower().endswith(".npy")
    )

    if not files:
        continue

    class_index = len(labels)
    labels.append(sign)

    for filename in files:
        path = os.path.join(sign_path, filename)
        sequence = np.load(path)

        if sequence.shape != (SEQ_LEN, 126):
            print("Skipping invalid sequence:", path, sequence.shape)
            continue

        X.append(normalize_seq(sequence))
        y.append(class_index)

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y, dtype=np.int32)

if len(labels) < 2:
    raise ValueError("At least two sentence classes are required.")

if len(X) == 0:
    raise ValueError("No valid keypoint sequences found.")

counts = np.bincount(y, minlength=len(labels))

print("Sentence classes:", len(labels))
print("Total samples:", len(X))
print("Feature shape:", X.shape)

for label, count in zip(labels, counts):
    print(f"{label}: {count} videos")

if np.any(counts < 2):
    missing = [
        labels[i] for i, count in enumerate(counts)
        if count < 2
    ]
    raise ValueError(
        "Each class needs at least 2 valid videos for this split: "
        + ", ".join(missing)
    )

test_count = max(
    int(np.ceil(0.2 * len(X))),
    len(labels)
)

if test_count >= len(X) or len(X) - test_count < len(labels):
    raise ValueError(
        "Not enough samples for a stratified train/test split. "
        "Add more videos to your sentence folders."
    )

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_count,
    stratify=y,
    random_state=42
)

def augment(X_data, y_data, copies=5):
    rng = np.random.default_rng(42)
    X_parts = [X_data]
    y_parts = [y_data]

    for _ in range(copies):
        scale = rng.uniform(
            0.98, 1.02, size=(len(X_data), 1, 1)
        )
        noise = rng.normal(0, 0.005, size=X_data.shape)

        X_parts.append(X_data * scale + noise)
        y_parts.append(y_data)

    return np.concatenate(X_parts), np.concatenate(y_parts)

X_train, y_train = augment(X_train, y_train)

y_train_cat = to_categorical(y_train, num_classes=len(labels))
y_test_cat = to_categorical(y_test, num_classes=len(labels))

model = Sequential([
    Input(shape=(SEQ_LEN, 90)),
    LSTM(64, return_sequences=True, activation="tanh"),
    Dropout(0.3),
    LSTM(128, return_sequences=False, activation="tanh"),
    Dense(64, activation="relu"),
    Dropout(0.4),
    Dense(len(labels), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

model.fit(
    X_train,
    y_train_cat,
    epochs=100,
    batch_size=16,
    validation_data=(X_test, y_test_cat),
    callbacks=[
        EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True
        )
    ]
)

os.makedirs(MODEL_DIR, exist_ok=True)

model.save(os.path.join(MODEL_DIR, "sentences_hands.h5"))

np.save(
    os.path.join(MODEL_DIR, "sentences_hands_labels.npy"),
    np.array(labels)
)

loss, accuracy = model.evaluate(X_test, y_test_cat, verbose=0)

print("\nTest accuracy:", round(float(accuracy), 4))

predictions = model.predict(X_test, verbose=0).argmax(axis=1)

print(
    classification_report(
        y_test,
        predictions,
        labels=list(range(len(labels))),
        target_names=labels,
        zero_division=0
    )
)

print("\nTraining completed.")
print("Model saved in:", MODEL_DIR)
