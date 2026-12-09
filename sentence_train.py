# -*- coding: utf-8 -*-
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import pickle

print("Loading data...", flush=True)

sequences = np.load(r"C:\ISL_project\sentences\sentence_sequences_aug.npy")
labels    = np.load(r"C:\ISL_project\sentences\sentence_labels_aug.npy")

print(f"Sequences shape : {sequences.shape}", flush=True)
print(f"Total classes   : {len(np.unique(labels))}", flush=True)

le = LabelEncoder()
labels_encoded = le.fit_transform(labels)
labels_cat     = to_categorical(labels_encoded)

X_train, X_test, y_train, y_test = train_test_split(
    sequences, labels_cat,
    test_size=0.2,
    random_state=42,
    stratify=labels_encoded
)

print(f"Training samples : {len(X_train)}", flush=True)
print(f"Testing samples  : {len(X_test)}", flush=True)

print("\nBuilding model...", flush=True)

model = Sequential([
    LSTM(256, return_sequences=True, input_shape=(60, 126)),
    BatchNormalization(),
    Dropout(0.3),

    LSTM(256, return_sequences=True),
    BatchNormalization(),
    Dropout(0.3),

    LSTM(128, return_sequences=True),
    BatchNormalization(),
    Dropout(0.3),

    LSTM(64),
    BatchNormalization(),
    Dropout(0.3),

    Dense(256, activation='relu'),
    Dropout(0.3),
    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dense(len(le.classes_), activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

early_stop = EarlyStopping(
    monitor='val_accuracy',
    patience=20,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=7,
    min_lr=0.000001
)

print("\nTraining...", flush=True)

model.fit(
    X_train, y_train,
    epochs=200,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early_stop, reduce_lr]
)

loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy: {accuracy * 100:.2f}%", flush=True)

model.save(r"C:\ISL_project\sentences\sentence_model.h5")
with open(r"C:\ISL_project\sentences\sentence_label_encoder.pkl", 'wb') as f:
    pickle.dump(le, f)

print("Model saved!", flush=True)