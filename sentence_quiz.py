# -*- coding: utf-8 -*-
import cv2
import mediapipe as mp
import numpy as np
import pickle
import random
import time
from tensorflow.keras.models import load_model
from collections import deque

print("Loading model...", flush=True)

model = load_model(r"C:\ISL_project\sentences\sentence_model.h5")
with open(r"C:\ISL_project\sentences\sentence_label_encoder.pkl", 'rb') as f:
    le = pickle.load(f)

all_sentences = list(le.classes_)

# ── mediapipe ─────────────────────────────────────────────────────────────────

mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
hands    = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    model_complexity=0
)

# ── helper ────────────────────────────────────────────────────────────────────

def get_keypoints(result):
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
    return frame_data

# ── main quiz loop ────────────────────────────────────────────────────────────

cap = cv2.VideoCapture(0)

PREP_TIME    = 4   # seconds to read the sentence
RECORD_TIME  = 8   # seconds to perform the gesture
RESULT_TIME  = 5   # seconds to show result

while True:
    target_sentence = random.choice(all_sentences)
    display_name    = target_sentence.replace("_", " ")

    sequence_buffer  = deque(maxlen=60)
    result_text      = ""
    accuracy_score   = 0.0
    recorded         = False
    hand_detected    = False

    print(f"\nTarget: {display_name}", flush=True)
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame   = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result  = hands.process(rgb)

        # Draw hand skeleton
        if result.multi_hand_landmarks:
            for handLms in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

        elapsed = time.time() - start_time

        # ── Phase 1: Prep (show sentence, countdown) ──
        if elapsed < PREP_TIME:
            remaining = int(PREP_TIME - elapsed) + 1
            cv2.rectangle(frame, (0, 0), (w, 120), (20, 20, 20), -1)
            cv2.putText(frame, "Get ready to sign:",
                        (10, 38), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 255), 2)
            cv2.putText(frame, display_name,
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX,
                        1.6, (0, 255, 255), 3)
            cv2.putText(frame, f"Starting in {remaining}s...",
                        (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 0), 2)

        # ── Phase 2: Recording ──
        elif elapsed < PREP_TIME + RECORD_TIME and not recorded:
            keypoints = get_keypoints(result)
            sequence_buffer.append(keypoints)

            # check if any hand was detected
            if result.multi_hand_landmarks:
                hand_detected = True

            time_left = int(PREP_TIME + RECORD_TIME - elapsed) + 1
            cv2.rectangle(frame, (0, 0), (w, 120), (0, 0, 100), -1)
            cv2.putText(frame, f"Signing: {display_name}",
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, (0, 255, 0), 2)

            # recording progress bar
            progress = (elapsed - PREP_TIME) / RECORD_TIME
            bar_w    = int(w * progress)
            cv2.rectangle(frame, (0, 100), (w, 115), (50, 50, 50), -1)
            cv2.rectangle(frame, (0, 100), (bar_w, 115), (0, 255, 0), -1)
            cv2.putText(frame, f"Recording... {time_left}s",
                        (10, 92), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (0, 255, 255), 2)

        # ── Phase 3: Predict ──
        elif not recorded:
            recorded = True

            if not hand_detected:
                result_text    = "No gesture detected"
                accuracy_score = 0.0
            elif len(sequence_buffer) > 0:
                # pad if needed
                while len(sequence_buffer) < 60:
                    sequence_buffer.appendleft([0.0] * 126)

                
                raw_seq = np.array(list(sequence_buffer))

                # normalize relative to wrist
                normalized = raw_seq.copy()
                for i in range(len(raw_seq)):
                    frame = raw_seq[i]
                    left_wrist  = frame[0:3]
                    right_wrist = frame[63:66]
                    for j in range(21):
                        idx = j * 3
                        if frame[idx] != 0.0:
                            normalized[i][idx]     = frame[idx]     - left_wrist[0]
                            normalized[i][idx + 1] = frame[idx + 1] - left_wrist[1]
                            normalized[i][idx + 2] = frame[idx + 2] - left_wrist[2]
                    for j in range(21):
                        idx = 63 + j * 3
                        if frame[idx] != 0.0:
                            normalized[i][idx]     = frame[idx]     - right_wrist[0]
                            normalized[i][idx + 1] = frame[idx + 1] - right_wrist[1]
                            normalized[i][idx + 2] = frame[idx + 2] - right_wrist[2]

                input_seq = normalized[np.newaxis, :, :]
                prediction = model.predict(input_seq, verbose=0)[0]

                target_idx     = list(le.classes_).index(target_sentence)
                accuracy_score = prediction[target_idx] * 100
                predicted_idx  = np.argmax(prediction)
                result_text    = le.classes_[predicted_idx].replace("_", " ")

        # ── Phase 4: Show result ──
        if recorded:
            color = (0, 255, 0) if accuracy_score >= 50 else (0, 0, 255)
            if result_text == "No gesture detected":
                color = (0, 165, 255)  # orange for no gesture

            cv2.rectangle(frame, (0, 0), (w, 175), (20, 20, 20), -1)
            cv2.putText(frame, f"Target   : {display_name}",
                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.85, (255, 255, 255), 2)
            cv2.putText(frame, f"You did  : {result_text}",
                        (10, 85), cv2.FONT_HERSHEY_SIMPLEX,
                        0.85, (255, 255, 0), 2)
            cv2.putText(frame, f"Accuracy : {accuracy_score:.1f}%",
                        (10, 145), cv2.FONT_HERSHEY_SIMPLEX,
                        1.4, color, 3)

            # auto go to next after RESULT_TIME seconds
            result_elapsed = elapsed - (PREP_TIME + RECORD_TIME)
            time_left_result = int(RESULT_TIME - result_elapsed) + 1
            cv2.putText(frame, f"Next sentence in {time_left_result}s  |  N = Next  |  Q = Quit",
                        (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (200, 200, 200), 1)

            if result_elapsed > RESULT_TIME:
                break

        else:
            cv2.putText(frame, "N = Next  |  Q = Quit",
                        (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (200, 200, 200), 1)

        cv2.imshow("SignLearn - Sentence Quiz", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            print("Quiz ended!", flush=True)
            exit()
        if key == ord('n'):
            break

cap.release()
cv2.destroyAllWindows()