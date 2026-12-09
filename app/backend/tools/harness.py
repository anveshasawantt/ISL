import os
import sys
import time
import json
import glob
import tempfile
import subprocess
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple

# Setup import path
TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(TOOLS_DIR)
APP_DIR = os.path.dirname(BACKEND_DIR)
ROOT_DIR = os.path.dirname(APP_DIR)

if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import imageio_ffmpeg
import ml
import scoring
from lessons import LessonRegistry

def get_ffmpeg_exe():
    return imageio_ffmpeg.get_ffmpeg_exe()

def encode_to_webm_640x480(input_video_path: str) -> str:
    """Re-encodes video to webm at 640x480 with ffmpeg to simulate browser MediaRecorder."""
    ffmpeg = get_ffmpeg_exe()
    tf = tempfile.NamedTemporaryFile(suffix=".webm", delete=False)
    out_path = tf.name
    tf.close()
    
    cmd = [
        ffmpeg, "-y", "-i", input_video_path,
        "-vf", "scale=640:480",
        "-c:v", "libvpx",
        "-b:v", "1.5M",
        out_path
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return out_path

def run_harness(
    max_videos_per_sign: int = 5,
    output_cm_csv: str = "backend/tools/confusion_matrix.csv"
) -> Dict[str, Any]:
    print(f"[HARNESS] Starting evaluation harness (max {max_videos_per_sign} videos per sign)...")
    dataset_dir = os.path.join(ROOT_DIR, "dataset")
    categories = ["BASIC_NEEDS", "EMERGENCY", "GREETINGS", "RELATIONS"]
    
    registry = LessonRegistry()
    _, all_labels, _ = ml.get_model_and_labels()
    
    results = []
    category_results = {c: [] for c in categories}
    
    t_start = time.time()
    total_clips = 0
    
    # We will build confusion pairs: (true_sign, detected_sign)
    confusion_pairs = {}
    
    # Per-stage timings collector
    timings = {
        "decode": [],
        "mediapipe": [],
        "window_inf": [],
        "total": []
    }

    for cat in categories:
        cat_path = os.path.join(dataset_dir, cat)
        if not os.path.exists(cat_path):
            continue
        
        signs = sorted(os.listdir(cat_path))
        for sign in signs:
            sign_path = os.path.join(cat_path, sign)
            if not os.path.isdir(sign_path):
                continue
            
            vids = sorted([f for f in os.listdir(sign_path) if f.lower().endswith((".mp4", ".avi", ".mov", ".webm"))])
            selected_vids = vids[:max_videos_per_sign]
            
            for vid in selected_vids:
                in_path = os.path.join(sign_path, vid)
                total_clips += 1
                
                # Re-encode to 640x480 webm
                webm_path = encode_to_webm_640x480(in_path)
                try:
                    with open(webm_path, "rb") as f:
                        video_bytes = f.read()
                    
                    t0 = time.time()
                    eval_res = ml.evaluate_video(
                        video_bytes=video_bytes,
                        filename="simulated_browser.webm",
                        target_category=cat,
                        target_sign=sign
                    )
                    t_eval = (time.time() - t0) * 1000.0
                    
                    if "error" in eval_res:
                        continue
                    
                    w_probs = eval_res["window_probabilities"]
                    labels = eval_res["labels"]
                    target_idx = eval_res["label_to_index"].get(f"{cat}|{sign}", 0)
                    
                    # Compute score
                    score = scoring.compute_score(w_probs, target_idx)
                    
                    # Detected sign
                    # Use scoring.detect_sign if available, else legacy argmax
                    if hasattr(scoring, "detect_sign"):
                        detected_raw, conf, top3 = scoring.detect_sign(w_probs, labels)
                    else:
                        window_target_probs = [w[target_idx] for w in w_probs]
                        best_w_idx = int(np.argmax(window_target_probs))
                        top_c = int(np.argmax(w_probs[best_w_idx]))
                        detected_raw = str(labels[top_c])
                    
                    if detected_raw and "|" in detected_raw:
                        det_cat, det_sign = detected_raw.split("|")
                    else:
                        det_sign = detected_raw or "None"
                    
                    is_correct = (det_sign.lower() == sign.lower())
                    
                    # Record confusion if not correct
                    if not is_correct and detected_raw:
                        pair = (f"{cat}|{sign}", detected_raw)
                        confusion_pairs[pair] = confusion_pairs.get(pair, 0) + 1
                    
                    # Timings
                    d_time = eval_res.get("decode_time_sec", 0) * 1000.0
                    m_time = eval_res.get("feature_extraction_time_sec", 0) * 1000.0
                    w_time = eval_res.get("windowing_inference_time_sec", 0) * 1000.0
                    
                    timings["decode"].append(d_time)
                    timings["mediapipe"].append(m_time)
                    timings["window_inf"].append(w_time)
                    timings["total"].append(t_eval)
                    
                    results.append({
                        "category": cat,
                        "target_sign": sign,
                        "file": vid,
                        "score": score,
                        "detected_sign": det_sign,
                        "detected_raw": detected_raw,
                        "correct": is_correct
                    })
                    category_results[cat].append({
                        "score": score,
                        "correct": is_correct
                    })
                    
                finally:
                    if os.path.exists(webm_path):
                        os.remove(webm_path)
                        
            print(f"[{cat}] Evaluated {sign}: {len(selected_vids)} clips")

    # Metrics computation
    total_samples = len(results)
    if total_samples == 0:
        print("[HARNESS] No clips evaluated.")
        return {}
    
    top1_acc = np.mean([1.0 if r["correct"] else 0.0 for r in results]) * 100.0
    mean_target_score = np.mean([r["score"] for r in results])
    
    p50_total = np.percentile(timings["total"], 50)
    p95_total = np.percentile(timings["total"], 95)
    
    p50_mp = np.percentile(timings["mediapipe"], 50)
    p95_mp = np.percentile(timings["mediapipe"], 95)
    
    p50_decode = np.percentile(timings["decode"], 50)
    p95_decode = np.percentile(timings["decode"], 95)
    
    p50_inf = np.percentile(timings["window_inf"], 50)
    p95_inf = np.percentile(timings["window_inf"], 95)
    
    # 15 Most confused sign pairs
    sorted_confusions = sorted(confusion_pairs.items(), key=lambda x: x[1], reverse=True)[:15]
    
    # Confusion matrix output
    all_label_names = [str(l) for l in all_labels]
    cm_df = pd.DataFrame(0, index=all_label_names, columns=all_label_names)
    for r in results:
        t_label = f"{r['category']}|{r['target_sign']}"
        d_label = r["detected_raw"]
        if t_label in cm_df.index and d_label in cm_df.columns:
            cm_df.loc[t_label, d_label] += 1
            
    os.makedirs(os.path.dirname(os.path.abspath(output_cm_csv)), exist_ok=True)
    cm_df.to_csv(output_cm_csv)
    print(f"[HARNESS] Confusion matrix saved to: {output_cm_csv}")
    
    report = {
        "total_clips": total_samples,
        "top1_accuracy": round(top1_acc, 2),
        "mean_target_score": round(mean_target_score, 2),
        "timings_ms": {
            "decode_p50": round(p50_decode, 1),
            "decode_p95": round(p95_decode, 1),
            "mediapipe_p50": round(p50_mp, 1),
            "mediapipe_p95": round(p95_mp, 1),
            "inference_p50": round(p50_inf, 1),
            "inference_p95": round(p95_inf, 1),
            "total_p50": round(p50_total, 1),
            "total_p95": round(p95_total, 1),
        },
        "top_confused_pairs": sorted_confusions
    }
    
    print("\n" + "="*60)
    print("EVALUATION HARNESS REPORT")
    print("="*60)
    print(f"Total Evaluated Clips: {report['total_clips']}")
    print(f"Top-1 Sign Accuracy:   {report['top1_accuracy']}%")
    print(f"Mean Target Score:     {report['mean_target_score']}%")
    print(f"Timings Total (p50):   {report['timings_ms']['total_p50']} ms")
    print(f"Timings Total (p95):   {report['timings_ms']['total_p95']} ms")
    print(f"MediaPipe p50:         {report['timings_ms']['mediapipe_p50']} ms")
    print("Top Confused Pairs:")
    for (t, d), count in sorted_confusions:
        print(f"  - Target: {t} -> Detected: {d} ({count} times)")
    print("="*60 + "\n")
    
    return report

if __name__ == "__main__":
    run_harness()
