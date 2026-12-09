import os
import sys
import math
import time
import queue
import tempfile
import threading
import joblib
import numpy as np
import cv2
import mediapipe as mp
import tensorflow as tf
from typing import Optional, Tuple, List, Dict, Any

# Import utils directly from root D:\ISL PROJECT\utils.py
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils import extract_hands, normalize_seq
from config import (
    MODEL_PATH,
    LABELS_PATH,
    ALPHABETS_MODEL_PATH,
    NUMBERS_MODEL_PATH,
    WINDOW_SECONDS,
    WINDOW_STRIDE_SECONDS,
    TARGET_FRAMES,
    MIN_VISIBLE_HAND_FRAMES,
    MIRROR_INPUT,
    MIN_WINDOW_HAND_RATIO,
    DEBUG_SAVE_UPLOADS
)

# Global models cache
_MODEL = None
_LABELS = None
_LABEL_TO_INDEX = {}

_ALPHABETS_MODEL = None
_NUMBERS_MODEL = None

# MediaPipe Hands Pool for Thread-safe Worker Concurrency
_HANDS_POOL = queue.Queue()
_POOL_SIZE = 4
_POOL_LOCK = threading.Lock()
_POOL_INITIALIZED = False

def init_hands_pool():
    global _POOL_INITIALIZED
    with _POOL_LOCK:
        if not _POOL_INITIALIZED:
            mp_hands = mp.solutions.hands
            for _ in range(_POOL_SIZE):
                h = mp_hands.Hands(
                    static_image_mode=False,
                    max_num_hands=2,
                    model_complexity=0,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5
                )
                _HANDS_POOL.put(h)
            _POOL_INITIALIZED = True
            print(f"[ML] Initialized MediaPipe Hands pool with {_POOL_SIZE} instances.")

def acquire_hands_instance():
    if not _POOL_INITIALIZED:
        init_hands_pool()
    try:
        return _HANDS_POOL.get(timeout=10.0)
    except queue.Empty:
        # Fallback to fresh instance if pool exhausted
        return mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

def release_hands_instance(hands_instance):
    try:
        if hasattr(hands_instance, 'reset'):
            hands_instance.reset()
        _HANDS_POOL.put(hands_instance, block=False)
    except queue.Full:
        hands_instance.close()

def get_model_and_labels():
    global _MODEL, _LABELS, _LABEL_TO_INDEX
    if _MODEL is None:
        print("[ML] Loading Keras LSTM model from:", MODEL_PATH)
        _MODEL = tf.keras.models.load_model(MODEL_PATH)
        _LABELS = np.load(LABELS_PATH)
        _LABEL_TO_INDEX = {str(lbl): idx for idx, lbl in enumerate(_LABELS)}
        # Warmup model with tf.function call
        dummy = np.zeros((1, TARGET_FRAMES, 90), dtype=np.float32)
        _MODEL(dummy, training=False)
        print(f"[ML] LSTM Model warmed up successfully. Total classes: {len(_LABELS)}")
    return _MODEL, _LABELS, _LABEL_TO_INDEX

def get_alphabets_model():
    global _ALPHABETS_MODEL
    if _ALPHABETS_MODEL is None and os.path.exists(ALPHABETS_MODEL_PATH):
        print("[ML] Loading Alphabets model from:", ALPHABETS_MODEL_PATH)
        _ALPHABETS_MODEL = joblib.load(ALPHABETS_MODEL_PATH)
    return _ALPHABETS_MODEL

def get_numbers_model():
    global _NUMBERS_MODEL
    if _NUMBERS_MODEL is None and os.path.exists(NUMBERS_MODEL_PATH):
        print("[ML] Loading Numbers model from:", NUMBERS_MODEL_PATH)
        _NUMBERS_MODEL = joblib.load(NUMBERS_MODEL_PATH)
    return _NUMBERS_MODEL

# ----------------- Feature-level Mirroring -----------------

def mirror_raw_features(feats_126: np.ndarray) -> np.ndarray:
    """
    Feature-level mirror on the raw (n, 126) landmark array before normalize_seq:
    x becomes 1 - x for every present landmark and the left and right 63-feature hand blocks are swapped.
    """
    feats = np.array(feats_126, dtype=np.float32).copy()
    is_2d = (feats.ndim == 2)
    if not is_2d:
        feats = np.expand_dims(feats, axis=0)

    out = np.zeros_like(feats)
    left = feats[:, :63].copy()
    right = feats[:, 63:126].copy()

    # Right block goes to left (0:63), left block goes to right (63:126)
    for src_block, target_slice in [(right, slice(0, 63)), (left, slice(63, 126))]:
        b = src_block.copy()
        for i in range(21):
            idx_x = i * 3
            lm_present = np.any(b[:, i*3:(i+1)*3] != 0, axis=1)
            b[lm_present, idx_x] = 1.0 - b[lm_present, idx_x]
        out[:, target_slice] = b

    return out if is_2d else out[0]

# ----------------- Angle and Feature extractors for RF Models -----------------

def calculate_angle(p1, p2, p3):
    v1 = np.array([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z])
    v2 = np.array([p3.x - p2.x, p3.y - p2.y, p3.z - p2.z])
    v1_norm = np.linalg.norm(v1)
    v2_norm = np.linalg.norm(v2)
    if v1_norm == 0 or v2_norm == 0:
        return 0.0
    cos_theta = np.dot(v1, v2) / (v1_norm * v2_norm)
    return math.degrees(math.acos(np.clip(cos_theta, -1.0, 1.0)))

def extract_angle_features(hand_landmarks):
    features = []
    wrist = hand_landmarks.landmark[0]
    for lm in hand_landmarks.landmark:
        features.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])
    lms = hand_landmarks.landmark
    triplets = [
        (0,1,2),(1,2,3),(2,3,4),(0,5,6),(5,6,7),(6,7,8),
        (0,9,10),(9,10,11),(10,11,12),(0,13,14),(13,14,15),(14,15,16),
        (0,17,18),(17,18,19),(18,19,20),(5,0,9),(9,0,13),(13,0,17),(5,0,17)
    ]
    for a, b, c in triplets:
        features.append(calculate_angle(lms[a], lms[b], lms[c]))
    return features

# ----------------- Video Frame Decoder -----------------

def decode_video_frames(
    video_bytes: bytes,
    filename: str = "video.mp4",
    duration_ms: Optional[float] = None
) -> Tuple[List[np.ndarray], float]:
    ext = os.path.splitext(filename)[1].lower() or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f:
        temp_input = f.name
        f.write(video_bytes)

    frames = []
    effective_fps = 30.0

    try:
        cap = cv2.VideoCapture(temp_input)
        if cap.isOpened():
            detected_fps = cap.get(cv2.CAP_PROP_FPS)
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(frame)
            cap.release()

        # If OpenCV failed or yielded 0 frames, convert with imageio-ffmpeg as fallback
        if len(frames) == 0:
            import imageio_ffmpeg
            import subprocess

            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            temp_output = temp_input + "_converted.mp4"
            cmd = [
                ffmpeg_exe, "-y", "-i", temp_input,
                "-c:v", "libx264", "-pix_fmt", "bgr24", temp_output
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            cap = cv2.VideoCapture(temp_output)
            if cap.isOpened():
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frames.append(frame)
                cap.release()
            if os.path.exists(temp_output):
                os.remove(temp_output)
    finally:
        if os.path.exists(temp_input):
            os.remove(temp_input)

    # Compute effective_fps from duration_ms if available
    decoded_count = len(frames)
    if duration_ms is not None and duration_ms > 100 and decoded_count > 0:
        effective_fps = decoded_count / (duration_ms / 1000.0)
    elif decoded_count > 0:
        # Fallback if no duration provided (e.g. dataset video or offline test)
        detected_fps = cap.get(cv2.CAP_PROP_FPS) if 'cap' in locals() and cap else 30.0
        effective_fps = float(detected_fps) if (detected_fps and detected_fps > 5) else 30.0

    print(f"[ML] Decoded {decoded_count} frames. effective_fps: {effective_fps:.2f} (duration_ms: {duration_ms})")
    return frames, effective_fps

# ----------------- Feature Extraction for LSTM -----------------

def process_video_frames(
    frames: List[np.ndarray],
    target_width: int = 480
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Extracts landmark features using a pooled fresh MediaPipe Hands instance.
    Downscales frames to target_width (480px) for speed without accuracy loss.
    """
    if not frames:
        return np.zeros((0, 126), dtype=np.float32), np.zeros(0, dtype=bool), 0.0

    all_features = []
    visible_mask = []

    hands_instance = acquire_hands_instance()
    try:
        for frame in frames:
            # Resize frame if needed
            h, w = frame.shape[:2]
            if w > target_width:
                target_h = int(round(h * (target_width / w)))
                proc_frame = cv2.resize(frame, (target_width, target_h), interpolation=cv2.INTER_AREA)
            else:
                proc_frame = frame

            rgb = cv2.cvtColor(proc_frame, cv2.COLOR_BGR2RGB)
            res = hands_instance.process(rgb)
            feats = extract_hands(res)
            all_features.append(feats)
            has_hand = bool(np.any(feats != 0))
            visible_mask.append(has_hand)
    finally:
        release_hands_instance(hands_instance)

    all_features = np.array(all_features, dtype=np.float32)
    visible_mask = np.array(visible_mask, dtype=bool)
    ratio = float(np.mean(visible_mask)) if len(visible_mask) > 0 else 0.0

    return all_features, visible_mask, ratio

# ----------------- Evaluation Pipeline for RF (ALPHABETS / NUMBERS) -----------------

def evaluate_rf_video(
    frames: List[np.ndarray],
    rf_model,
    target_class: str
):
    visible_count = 0
    predictions_probs = []

    classes = list(rf_model.classes_)
    target_idx = None
    target_norm = target_class.strip().upper()
    for idx, c in enumerate(classes):
        if str(c).strip().upper() == target_norm:
            target_idx = idx
            break

    if target_idx is None:
        target_idx = 0

    hands_instance = acquire_hands_instance()
    try:
        for frame in frames:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands_instance.process(rgb)
            if res.multi_hand_landmarks:
                visible_count += 1
                if len(res.multi_hand_landmarks) == 2:
                    f1 = extract_angle_features(res.multi_hand_landmarks[0])
                    f2 = extract_angle_features(res.multi_hand_landmarks[1])
                    feats = f1 + f2
                else:
                    f1 = extract_angle_features(res.multi_hand_landmarks[0])
                    feats = f1 + [0.0] * 82
                probs = rf_model.predict_proba(np.array([feats]))[0]
                predictions_probs.append(probs)
    finally:
        release_hands_instance(hands_instance)

    ratio = visible_count / len(frames) if frames else 0.0

    if visible_count < MIN_VISIBLE_HAND_FRAMES or not predictions_probs:
        return {
            "error": "No hands detected, record again",
            "hands_visible_count": visible_count,
            "hands_visible_ratio": ratio,
        }

    window_probs = np.array(predictions_probs)

    return {
        "success": True,
        "window_probabilities": window_probs,
        "hands_visible_ratio": ratio,
        "hands_visible_count": visible_count,
        "labels": np.array(classes),
        "target_index": target_idx,
        "is_rf": True
    }

# ----------------- Window Generation with Validity Filtering -----------------

def generate_windows_for_features(
    raw_features: np.ndarray,
    visible_mask: np.ndarray,
    effective_fps: float,
    window_scale: float = 1.0,
    min_hand_ratio: float = MIN_WINDOW_HAND_RATIO
) -> Tuple[List[np.ndarray], List[float]]:
    """
    Generates normalized 30-frame sequence windows from raw features.
    Drops the first and last 0.3s of the visible hands span.
    Filters windows by MIN_WINDOW_HAND_RATIO (0.8).
    Falls back to highest hand ratio windows if none meet threshold.
    """
    total_frames = len(raw_features)
    if total_frames == 0 or not np.any(visible_mask):
        return [], []

    first_vis = int(np.where(visible_mask)[0][0])
    last_vis = int(np.where(visible_mask)[0][-1])
    
    # Drop first and last 0.3s of visible span
    drop_frames = int(round(0.3 * effective_fps))
    span_start = first_vis + drop_frames
    span_end = last_vis - drop_frames + 1

    if span_end - span_start < TARGET_FRAMES:
        span_start = first_vis
        span_end = last_vis + 1

    span_feats = raw_features[span_start:span_end]
    span_mask = visible_mask[span_start:span_end]

    if len(span_feats) == 0:
        span_feats = raw_features[first_vis:last_vis + 1]
        span_mask = visible_mask[first_vis:last_vis + 1]

    win_len = max(int(round(WINDOW_SECONDS * window_scale * effective_fps)), TARGET_FRAMES)
    stride = max(1, int(round(WINDOW_STRIDE_SECONDS * effective_fps)))

    candidate_windows = []
    candidate_ratios = []

    if len(span_feats) <= win_len:
        idx = np.linspace(0, len(span_feats) - 1, TARGET_FRAMES).astype(int)
        ratio = float(np.mean(span_mask))
        candidate_windows.append(normalize_seq(span_feats[idx]))
        candidate_ratios.append(ratio)
    else:
        start = 0
        while start + win_len <= len(span_feats):
            w = span_feats[start : start + win_len]
            m = span_mask[start : start + win_len]
            ratio = float(np.mean(m))
            idx = np.linspace(0, len(w) - 1, TARGET_FRAMES).astype(int)
            candidate_windows.append(normalize_seq(w[idx]))
            candidate_ratios.append(ratio)
            start += stride
        if start - stride + win_len < len(span_feats):
            w = span_feats[-win_len:]
            m = span_mask[-win_len:]
            ratio = float(np.mean(m))
            idx = np.linspace(0, len(w) - 1, TARGET_FRAMES).astype(int)
            candidate_windows.append(normalize_seq(w[idx]))
            candidate_ratios.append(ratio)

    # Filter by min_hand_ratio
    valid_windows = []
    valid_ratios = []
    for w, r in zip(candidate_windows, candidate_ratios):
        if r >= min_hand_ratio:
            valid_windows.append(w)
            valid_ratios.append(r)

    # Fallback to top candidate windows if none pass ratio threshold
    if not valid_windows and candidate_windows:
        best_indices = np.argsort(candidate_ratios)[::-1][:min(3, len(candidate_windows))]
        for i in best_indices:
            valid_windows.append(candidate_windows[i])
            valid_ratios.append(candidate_ratios[i])

    return valid_windows, valid_ratios

# ----------------- Main evaluate_video Dispatcher -----------------

def evaluate_video(
    video_bytes: bytes,
    filename: str,
    target_category: str,
    target_sign: str,
    duration_ms: Optional[float] = None,
    mirror_input: bool = MIRROR_INPUT
) -> Dict[str, Any]:
    # Stage 1: Decode video frames
    t_start = time.time()
    frames, effective_fps = decode_video_frames(video_bytes, filename, duration_ms)
    t_decode = time.time() - t_start
    frame_count = len(frames)
    if not frames:
        raise ValueError("Could not decode any frames from the submitted video.")

    cat_upper = target_category.strip().upper()

    # Route ALPHABETS to Random Forest
    if cat_upper == "ALPHABETS":
        alph_model = get_alphabets_model()
        if alph_model is not None:
            t_rf = time.time()
            result = evaluate_rf_video(frames, alph_model, target_sign)
            result["frame_count"] = frame_count
            result["fps"] = effective_fps
            result["timings_ms"] = {
                "decode": round(t_decode * 1000.0, 1),
                "rf_inference": round((time.time() - t_rf) * 1000.0, 1),
                "total": round((time.time() - t_start) * 1000.0, 1)
            }
            return result

    # Route NUMBERS to Random Forest
    if cat_upper == "NUMBERS":
        num_model = get_numbers_model()
        if num_model is not None:
            clean_sign = target_sign.split()[0].upper()
            t_rf = time.time()
            result = evaluate_rf_video(frames, num_model, clean_sign)
            result["frame_count"] = frame_count
            result["fps"] = effective_fps
            result["timings_ms"] = {
                "decode": round(t_decode * 1000.0, 1),
                "rf_inference": round((time.time() - t_rf) * 1000.0, 1),
                "total": round((time.time() - t_start) * 1000.0, 1)
            }
            return result

    # Standard LSTM Evaluation (GREETINGS, RELATIONS, EMERGENCY, BASIC_NEEDS)
    t_load_start = time.time()
    model, labels, label_to_index = get_model_and_labels()
    t_load = time.time() - t_load_start

    # Stage 3: Feature extraction (MediaPipe per-frame processing)
    t_feat_start = time.time()
    features, visible_mask, hands_ratio = process_video_frames(frames, target_width=480)
    t_feat = time.time() - t_feat_start
    visible_count = int(np.sum(visible_mask))

    if visible_count < MIN_VISIBLE_HAND_FRAMES:
        return {
            "error": "No hands detected, record again",
            "hands_visible_count": visible_count,
            "hands_visible_ratio": hands_ratio,
            "frame_count": frame_count,
            "fps": effective_fps,
            "timings_ms": {
                "decode": round(t_decode * 1000.0, 1),
                "mediapipe": round(t_feat * 1000.0, 1),
                "total": round((time.time() - t_start) * 1000.0, 1)
            }
        }

    # Stage 4: Windowing (0.75x, 1x, 1.25x scales)
    t_win_start = time.time()
    all_windows = []
    for scale in [0.75, 1.0, 1.25]:
        wins, _ = generate_windows_for_features(
            raw_features=features,
            visible_mask=visible_mask,
            effective_fps=effective_fps,
            window_scale=scale
        )
        all_windows.extend(wins)

    if not all_windows:
        # Fallback to single scale over entire visible span
        first_vis = int(np.where(visible_mask)[0][0])
        last_vis = int(np.where(visible_mask)[0][-1])
        span = features[first_vis:last_vis+1]
        idx = np.linspace(0, len(span)-1, TARGET_FRAMES).astype(int)
        all_windows.append(normalize_seq(span[idx]))

    # Stage 5: Batched Model Inference in a single call: model(batch, training=False)
    batch_x = np.array(all_windows, dtype=np.float32)
    preds = model(batch_x, training=False).numpy()
    t_win_inf = time.time() - t_win_start

    # Compute optional mirrored score if requested
    score_alt_mirror = None
    if DEBUG_SAVE_UPLOADS:
        mirrored_raw = mirror_raw_features(features)
        mir_windows = []
        for scale in [0.75, 1.0, 1.25]:
            wins, _ = generate_windows_for_features(
                raw_features=mirrored_raw,
                visible_mask=visible_mask,
                effective_fps=effective_fps,
                window_scale=scale
            )
            mir_windows.extend(wins)
        if mir_windows:
            mir_batch = np.array(mir_windows, dtype=np.float32)
            mir_preds = model(mir_batch, training=False).numpy()
            target_idx = label_to_index.get(f"{cat_upper}|{target_sign}", 0)
            from scoring import compute_score
            score_alt_mirror = compute_score(mir_preds, target_idx)

    t_total = time.time() - t_start

    return {
        "success": True,
        "window_probabilities": preds,
        "hands_visible_ratio": hands_ratio,
        "hands_visible_count": visible_count,
        "labels": labels,
        "label_to_index": label_to_index,
        "is_rf": False,
        "frame_count": frame_count,
        "fps": effective_fps,
        "score_alt_mirror": score_alt_mirror,
        "timings_ms": {
            "decode": round(t_decode * 1000.0, 1),
            "mediapipe": round(t_feat * 1000.0, 1),
            "windowing_inference": round(t_win_inf * 1000.0, 1),
            "total": round(t_total * 1000.0, 1)
        },
        "decode_time_sec": t_decode,
        "feature_extraction_time_sec": t_feat,
        "windowing_inference_time_sec": t_win_inf
    }
