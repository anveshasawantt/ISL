
import cv2
import os
import numpy as np
import mediapipe as mp
from utils import extract_hands

SEQ_LEN = 30
DATA_DIR = "."
OUT_DIR = "keypoints_hands"

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")

mp_hands = mp.solutions.hands
total = 0

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as hands:

    for sign in sorted(os.listdir(DATA_DIR)):
        sign_path = os.path.join(DATA_DIR, sign)

        if not os.path.isdir(sign_path):
            continue

        if sign in ("keypoints_hands", "models", "__pycache__", ".git", ".venv", "venv"):
            continue

        videos = [
            f for f in os.listdir(sign_path)
            if f.lower().endswith(VIDEO_EXTENSIONS)
        ]

        if not videos:
            continue

        output_sign_dir = os.path.join(OUT_DIR, sign)
        os.makedirs(output_sign_dir, exist_ok=True)

        saved = 0

        print(f"\nProcessing sentence: {sign}")

        for vid in sorted(videos):
            video_path = os.path.join(sign_path, vid)
            cap = cv2.VideoCapture(video_path)

            frames = []

            while True:
                ok, frame = cap.read()

                if not ok:
                    break

                result = hands.process(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                )

                frames.append(extract_hands(result))

            cap.release()

            if len(frames) < 5:
                print("Skipped:", vid)
                continue

            indices = np.linspace(
                0, len(frames) - 1, SEQ_LEN
            ).astype(int)

            sequence = np.array(frames, dtype=np.float32)[indices]

            output_name = os.path.splitext(vid)[0] + ".npy"
            output_path = os.path.join(output_sign_dir, output_name)

            np.save(output_path, sequence)

            saved += 1

        total += saved
        print(f"{sign}: {len(videos)} videos, saved {saved}")

print("\nTOTAL videos processed:", total)
