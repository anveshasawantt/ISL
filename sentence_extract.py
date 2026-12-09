# -*- coding: utf-8 -*-
import cv2
import mediapipe as mp
import numpy as np
import os

print("Starting sentence extraction...", flush=True)

mp_hands = mp.solutions.hands
hands    = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5
)

SEQUENCE_LENGTH = 60
dataset_path = r"C:\ISL_project\sentences"
output_path  = r"C:\ISL_project\sentences"

sequences = []
labels    = []
skipped   = 0
processed = 0

for sentence in sorted(os.listdir(dataset_path)):
    sentence_path = os.path.join(dataset_path, sentence)
    if not os.path.isdir(sentence_path):
        continue

    video_count = 0

    for video_file in os.listdir(sentence_path):
        if not video_file.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
            continue

        video_path = os.path.join(sentence_path, video_file)
        cap        = cv2.VideoCapture(video_path)
        frame_data_list = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            frame_data = [0.0] * 126

            if result.multi_hand_landmarks and result.multi_handedness:
                left_kp  = [0.0] * 63
                right_kp = [0.0] * 63

                for hand_lms, handedness in zip(
                    result.multi_hand_landmarks,
                    result.multi_handedness
                ):
                    label_hand = handedness.classification[0].label
                    kp = []
                    for lm in hand_lms.landmark:
                        kp.extend([lm.x, lm.y, lm.z])

                    if label_hand == 'Left':
                        left_kp = kp
                    else:
                        right_kp = kp

                frame_data = left_kp + right_kp

            frame_data_list.append(frame_data)

        cap.release()

        if len(frame_data_list) == 0:
            skipped += 1
            continue

        if len(frame_data_list) >= SEQUENCE_LENGTH:
            frame_data_list = frame_data_list[:SEQUENCE_LENGTH]
        else:
            while len(frame_data_list) < SEQUENCE_LENGTH:
                frame_data_list.append([0.0] * 126)

        sequences.append(frame_data_list)
        labels.append(sentence)
        processed += 1
        video_count += 1

    print(f"{sentence} -> {video_count} videos processed", flush=True)

print("\nSaving...", flush=True)
np.save(os.path.join(output_path, "sentence_sequences.npy"), np.array(sequences))
np.save(os.path.join(output_path, "sentence_labels.npy"),    np.array(labels))

print(f"Done!", flush=True)
print(f"Processed : {processed} videos", flush=True)
print(f"Skipped   : {skipped} videos", flush=True)
print(f"Shape     : {np.array(sequences).shape}", flush=True)