# -*- coding: utf-8 -*-
import numpy as np

print("Loading normalized data...", flush=True)

sequences = np.load(r"C:\ISL_project\sentences\sentence_sequences_norm.npy")
labels    = np.load(r"C:\ISL_project\sentences\sentence_labels_norm.npy")

print(f"Original shape : {sequences.shape}", flush=True)

augmented_sequences = list(sequences)
augmented_labels    = list(labels)

def add_noise(sequence, noise_level=0.01):
    noise = np.random.normal(0, noise_level, sequence.shape)
    return sequence + noise

def time_stretch(sequence, factor=0.9):
    length     = len(sequence)
    new_length = int(length * factor)
    indices    = np.linspace(0, length - 1, new_length).astype(int)
    stretched  = sequence[indices]
    while len(stretched) < length:
        stretched = np.vstack([stretched, stretched[-1]])
    return stretched[:length]

def flip_hands(sequence):
    flipped = sequence.copy()
    flipped[:, :63] = sequence[:, 63:]
    flipped[:, 63:] = sequence[:, :63]
    return flipped

def scale_sequence(sequence, scale=0.9):
    return sequence * scale

def time_reverse(sequence):
    return sequence[::-1]

print("Augmenting 15x...", flush=True)

for i in range(len(sequences)):
    seq   = sequences[i]
    label = labels[i]

    augmented_sequences.append(add_noise(seq, 0.005))
    augmented_labels.append(label)

    augmented_sequences.append(add_noise(seq, 0.01))
    augmented_labels.append(label)

    augmented_sequences.append(add_noise(seq, 0.02))
    augmented_labels.append(label)

    augmented_sequences.append(add_noise(seq, 0.03))
    augmented_labels.append(label)

    augmented_sequences.append(time_stretch(seq, 0.85))
    augmented_labels.append(label)

    augmented_sequences.append(time_stretch(seq, 0.75))
    augmented_labels.append(label)

    augmented_sequences.append(time_stretch(seq, 0.95))
    augmented_labels.append(label)

    augmented_sequences.append(flip_hands(seq))
    augmented_labels.append(label)

    augmented_sequences.append(add_noise(flip_hands(seq), 0.01))
    augmented_labels.append(label)

    augmented_sequences.append(scale_sequence(seq, 0.9))
    augmented_labels.append(label)

    augmented_sequences.append(scale_sequence(seq, 1.1))
    augmented_labels.append(label)

    augmented_sequences.append(add_noise(time_stretch(seq, 0.9), 0.01))
    augmented_labels.append(label)

    augmented_sequences.append(time_reverse(seq))
    augmented_labels.append(label)

    augmented_sequences.append(add_noise(scale_sequence(seq, 0.95), 0.005))
    augmented_labels.append(label)

    augmented_sequences.append(add_noise(flip_hands(time_stretch(seq, 0.85)), 0.01))
    augmented_labels.append(label)

augmented_sequences = np.array(augmented_sequences)
augmented_labels    = np.array(augmented_labels)

print(f"Augmented shape : {augmented_sequences.shape}", flush=True)
print(f"Augmented count : {len(augmented_sequences)}", flush=True)

np.save(r"C:\ISL_project\sentences\sentence_sequences_aug.npy", augmented_sequences)
np.save(r"C:\ISL_project\sentences\sentence_labels_aug.npy",    augmented_labels)

print("Saved!", flush=True)