
import cv2
import time
import numpy as np
import mediapipe as mp
from collections import deque, Counter
from tensorflow.keras.models import load_model
from utils import extract_hands, normalize_seq

MODEL_PATH = "models/sentences_hands.h5"
LABELS_PATH = "models/sentences_hands_labels.npy"

SEQ_LEN = 30
WINDOW = 45
PREDICT_EVERY = 5
THRESHOLD = 0.55
SMOOTH = 5
MIN_HAND_FRAMES = 8

model = load_model(MODEL_PATH)
labels = np.load(LABELS_PATH, allow_pickle=False)

model(np.zeros((1, SEQ_LEN, 90), dtype=np.float32), training=False)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

def predict(frames):
    indices = np.linspace(
        0, len(frames) - 1, SEQ_LEN
    ).astype(int)

    sequence = np.asarray(frames, dtype=np.float32)[indices]
    sequence = normalize_seq(sequence).astype(np.float32)[None, ...]

    probabilities = model(sequence, training=False).numpy()[0]
    best_index = int(np.argmax(probabilities))

    return str(labels[best_index]), float(probabilities[best_index])

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError(
        "Could not open webcam. Close other camera applications and try again."
    )

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

buffer = deque(maxlen=WINDOW)
hand_flags = deque(maxlen=WINDOW)
recent = deque(maxlen=SMOOTH)

live = False
recording = False
record_frames = []
record_start = 0.0
record_seconds = 8.0

text = "SPACE = record | L = live | Q = quit"
frame_count = 0
previous_time = time.time()
fps = 0.0

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as hands:

    while cap.isOpened():
        ok, frame = cap.read()

        if not ok:
            print("Could not read webcam frame.")
            break

        frame = cv2.flip(frame, 1)

        result = hands.process(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )

        features = extract_hands(result)
        has_hand = bool(result.multi_hand_landmarks)
        frame_count += 1

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

        if recording:
            record_frames.append(features)
            elapsed = time.time() - record_start
            remaining = max(0.0, record_seconds - elapsed)
            text = f"RECORDING... {remaining:.1f}s"

            if elapsed >= record_seconds:
                recording = False

                detected_frames = sum(
                    np.any(np.asarray(f) != 0)
                    for f in record_frames
                )

                if detected_frames >= MIN_HAND_FRAMES:
                    sentence, confidence = predict(record_frames)
                    text = f"{sentence} ({confidence:.2f})"
                else:
                    text = "No hands detected. Try again."

        elif live:
            buffer.append(features)
            hand_flags.append(has_hand)

            if (
                len(buffer) == WINDOW
                and sum(hand_flags) >= MIN_HAND_FRAMES
                and frame_count % PREDICT_EVERY == 0
            ):
                sentence, confidence = predict(list(buffer))

                if confidence >= THRESHOLD:
                    recent.append(sentence)
                else:
                    recent.append("Uncertain")

                most_common, count = Counter(recent).most_common(1)[0]

                if count >= 3:
                    text = most_common

            elif sum(hand_flags) < MIN_HAND_FRAMES:
                recent.clear()
                text = "LIVE: show a sign to the camera"

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - previous_time, 1e-6)
        previous_time = now

        cv2.rectangle(
            frame, (0, 0), (frame.shape[1], 55), (0, 0, 0), -1
        )
        cv2.putText(
            frame, text[:65], (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2
        )
        cv2.putText(
            frame,
            f"FPS: {fps:.0f} | {'LIVE' if live else 'PRESS'}",
            (10, frame.shape[0] - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
        )

        cv2.imshow("Sentence Recognition - ISL", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord(" ") and not recording:
            recording = True
            record_frames = []
            record_start = time.time()
            live = False
            buffer.clear()
            hand_flags.clear()
            recent.clear()

        elif key == ord("l"):
            live = not live
            recording = False
            buffer.clear()
            hand_flags.clear()
            recent.clear()
            text = (
                "LIVE: show a sign to the camera"
                if live else "SPACE = record | L = live | Q = quit"
            )

cap.release()
cv2.destroyAllWindows()
