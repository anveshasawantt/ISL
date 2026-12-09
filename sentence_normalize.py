# -*- coding: utf-8 -*-
import numpy as np

print("Loading data...", flush=True)

sequences = np.load(r"C:\ISL_project\sentences\sentence_sequences.npy")
labels    = np.load(r"C:\ISL_project\sentences\sentence_labels.npy")

print(f"Original shape : {sequences.shape}", flush=True)

def normalize_sequence(sequence):
    normalized = sequence.copy()
    for i in range(len(sequence)):
        frame = sequence[i]

        # right hand wrist is at index 63,64,65 (first point of right hand)
        # left hand wrist is at index 0,1,2 (first point of left hand)

        left_wrist  = frame[0:3]
        right_wrist = frame[63:66]

        # normalize left hand relative to left wrist
        for j in range(21):
            idx = j * 3
            if frame[idx] != 0.0:  # only if hand detected
                normalized[i][idx]     = frame[idx]     - left_wrist[0]
                normalized[i][idx + 1] = frame[idx + 1] - left_wrist[1]
                normalized[i][idx + 2] = frame[idx + 2] - left_wrist[2]

        # normalize right hand relative to right wrist
        for j in range(21):
            idx = 63 + j * 3
            if frame[idx] != 0.0:  # only if hand detected
                normalized[i][idx]     = frame[idx]     - right_wrist[0]
                normalized[i][idx + 1] = frame[idx + 1] - right_wrist[1]
                normalized[i][idx + 2] = frame[idx + 2] - right_wrist[2]

    return normalized

print("Normalizing...", flush=True)

normalized_sequences = np.array([normalize_sequence(seq) for seq in sequences])

print(f"Normalized shape : {normalized_sequences.shape}", flush=True)

np.save(r"C:\ISL_project\sentences\sentence_sequences_norm.npy", normalized_sequences)
np.save(r"C:\ISL_project\sentences\sentence_labels_norm.npy", labels)

print("Saved!", flush=True)