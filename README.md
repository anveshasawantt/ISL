# ISL (Indian Sign Language) Full-Stack Learning App

A full-stack, production-grade Indian Sign Language learning and real-time evaluation platform. The backend runs MediaPipe Hands and a TensorFlow Keras LSTM neural network to score user sign performances with zero mock data. The frontend is built with React, Vite, TypeScript, and a bold Neo-Brutalist design aesthetic.

---

## 1. Project Overview & Architecture

- **Backend**: Python FastAPI with SQLite (`app/backend/isl_app.db`), SQLAlchemy ORM, PyJWT authentication, bcrypt password hashing, and real-time video evaluation using TensorFlow and MediaPipe.
- **Machine Learning Integration**: Imports `utils.py` directly from `D:\ISL PROJECT\utils.py` (`extract_hands` and `normalize_seq`). Evaluates user recordings through sliding windows resampled to 30 frames with `np.linspace`.
- **Frontend**: React + Vite + TypeScript with Tailwind CSS in `app/frontend`. Full-bleed edge-to-edge layout, 3.5px solid black borders, hard zero-blur offset shadows (`6px 6px 0 #000`), saturated palette (`#FFE500`, `#FF4D8D`, `#3D5AFE`, `#00C853`, `#FF3B30`), and zero emojis.
- **Tutorial & Streaming**: HTTP Range request video streaming (`GET /api/tutorial/{category}/{sign}`) with seeking support and playback speed controls (0.25x - 1.5x).

---

## 2. Setup & Installation

### Prerequisites
- Python 3.10+ (tested on Python 3.11)
- Node.js 18+ and npm
- Webcam device connected for practice and quiz modes

### Installation Steps

1. **Install Backend Dependencies**:
   ```bash
   cd "D:\ISL PROJECT"
   pip install -r requirements.txt
   ```

2. **Install Frontend Dependencies**:
   ```bash
   cd "D:\ISL PROJECT\app\frontend"
   npm install
   ```

---

## 3. How to Run

### Option A: One-Command Startup (Windows)
Double-click or run:
```cmd
run_all.bat
```
This launches both the FastAPI backend (port 8000) and the Vite frontend (port 5173 with proxy) in separate console windows.

### Option B: Manual Startup

1. **Start Backend**:
   ```bash
   cd "D:\ISL PROJECT\app\backend"
   python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
   ```

2. **Start Frontend**:
   ```bash
   cd "D:\ISL PROJECT\app\frontend"
   npm run dev
   ```

3. Open your browser at:
   `http://localhost:5173`

---

## 4. Configuration Options (`app/backend/config.py`)

All core rules and hyperparameters are centralized in `app/backend/config.py`:

| Setting | Default Value | Description |
|---|---|---|
| `CATEGORY_ORDER` | `["ALPHABETS", "NUMBERS", "GREETINGS", "RELATIONS", "EMERGENCY", "SENTENCES"]` | Ordering of categories. Discovered folders are appended before SENTENCES. |
| `COMING_SOON_CATEGORIES` | `["SENTENCES"]` | Displayed as locked cards with a padlock icon, never clickable, excluded from overall progress. |
| `ENFORCE_CATEGORY_LOCKS` | `False` | When `False`, all active categories are open. When `True`, category N+1 unlocks only after category N is COMPLETED. |
| `QUIZ_GATES_NEXT_CATEGORY` | `True` | When `True`, category completion requires both all signs passed (score >= 70) AND quiz passed (score >= 70). When `False`, passing all signs completes the category. |
| `WINDOW_SECONDS` | `5.37` | Sliding window length in seconds. Derived from the median duration of 501 dataset videos. |
| `WINDOW_STRIDE_SECONDS` | `0.25` | Stride step when sliding the analysis window over visible-hand spans. |
| `MIRROR_INPUT` | `False` | When `True`, flips input video frames horizontally before extraction. |
| `QUIZ_MAX_QUESTIONS` | `None` | Max questions per quiz attempt (`None` tests all signs in random order). |
| `PASS_THRESHOLD` | `70` | Passing score threshold for practice and quiz questions. |

---

## 5. Assumptions

1. **Tutorial Directory Structure**: The tutorial videos reside under `tutorial/LESSONS/<CATEGORY>/` and `tutorial/<CATEGORY>/`. Category folder names ending with ` ok` (e.g., `PEOPLE AND RELATIONS ok`, `BASIC NEEDS ok`) are automatically normalized to their canonical names (`RELATIONS`, `BASIC_NEEDS`, etc.).
2. **Signs without Trained Models**: Signs present in the tutorial directory without corresponding model labels (e.g. `ALPHABETS` and `NUMBERS`) show their full tutorial videos, while their practice button clearly displays the message: *"No trained model for this sign yet"*.
3. **Webcam Browser Compatibility**: MediaRecorder records video in WebM format. When received on the backend, OpenCV decodes the video. If OpenCV fails to read the WebM container, `imageio-ffmpeg` automatically converts the video to MP4/BGR24 before running MediaPipe.
4. **Timezone Handling**: The client browser sends its IANA timezone (e.g. `Asia/Kolkata` or `America/New_York`) via the `X-Timezone` header so that practice and quiz attempts correctly group into calendar days for streak calculation.
5. **Root Directory Integrity**: No existing root files were modified or deleted. Backend and frontend reside entirely in `app/backend` and `app/frontend`.

---

## 6. Verification and Quality Checks

Run the automated backend test suite:
```bash
python app/backend/tests/test_evaluate.py
```
This tests:
1. Two real videos from `dataset/` (`GREETINGS/hello` and `EMERGENCY/fire`) evaluated against their correct targets (scoring 99% and 100%).
2. The `hello` video evaluated against an incorrect target (`EMERGENCY/fire`), scoring 0% with detected sign accurately matching "hello".
3. Default lock behavior (`SENTENCES` returns 403, other categories accessible).
4. Quiz gating (quiz returns 403 until all category signs are passed).
5. Sequential lock enforcement (`ENFORCE_CATEGORY_LOCKS = True` locks later categories with clear reason, restored to `False`).
6. Quiz question consistency, superseded resets, and latest-recording average calculation.

---

## 7. Pipeline Improvements, Accuracy Fixes & Benchmarks

### 7.1 Root Causes Found & Fixes Applied

1. **Incorrect Detected Sign (Problem B)**:
   - *Root Cause*: `detected_sign` was previously selected by taking the argmax of the model's prediction vector on the *best target window*. When a user performed a non-target sign (e.g. "police" when the target was "hello"), the best target window was simply the video moment that most resembled "hello" (typically a transition frame or entering hand), causing `detected_sign` to report noise.
   - *Fix*: Implemented `detect_sign(window_probabilities, labels, k=5, threshold=0.5)` in `app/backend/scoring.py`. It selects the top $K=5$ windows with the highest peak class probability, averages their probability vectors across windows, and returns the argmax only if the confidence meets $\ge 0.50$. Otherwise, it returns `null` ("Could not match any sign clearly"). Target scoring continues to use `compute_score()`.
   - *UI Update*: Displays `LOOKS LIKE: <sign> (<percent>)` when the detected sign differs from the target.

2. **Frame Rate & Resampling Timing Discrepancies**:
   - *Root Cause*: Browser MediaRecorder WebM files frequently lack proper FPS container metadata, leading OpenCV's `CAP_PROP_FPS` to default to arbitrary frame rates and distorting time-span resampling.
   - *Fix*: Frontend records recording duration using high-precision `performance.now()` and transmits `duration_ms`. The backend computes `effective_fps = decoded_frames / (duration_ms / 1000)` and uses it for all window calculation and 30-frame resampling.

3. **Window Validity & Boundary Trimming**:
   - *Fix*: Filters candidate windows with `MIN_WINDOW_HAND_RATIO = 0.8` (requiring $\ge 80\%$ visible hand landmarks). Automatically trims the first and last 0.3 seconds of visible-hand spans to eliminate hand entrance/exit transition noise.

4. **Batch Inference & Frame Preprocessing**:
   - *Fix*: All sliding windows across multiple scales ($0.75\times, 1.0\times, 1.25\times$) are batched and passed into the neural network in a single `model(batch, training=False)` call warmed up at startup. MediaPipe processes frames pre-scaled to 480px width, preserving landmark accuracy while avoiding unneeded decode overhead.
   - *Concurrency*: Implemented a thread-safe pool of MediaPipe `Hands` instances with state reset (`hands.reset()`) per request to prevent cross-request tracking contamination.

5. **Feature-Level Mirroring**:
   - *Fix*: Replaced frame-level OpenCV flipping with feature-level landmark mirroring: $x \leftarrow 1 - x$ for each landmark and swapped left/right 63-feature hand blocks before sequence normalization. Enabled `score_alt_mirror` in debug uploads.

6. **Reset Controls (Practice & Quiz)**:
   - *Practice*: Added `RESET (R)` button to immediately cancel countdown, stop recording, abort active analysis uploads via `AbortController`, or clear results without deleting saved records. Added `RESET VIDEO` in tutorial controls (pauses, seeks 0:00, 1x speed, loop off).
   - *Quiz*: Added `RESET QUESTION (R)` allowing re-recording of the current question. Results in the database are flagged with `superseded = True` so only the latest recording counts towards the quiz average.

---

### 7.2 Before / After Evaluation Harness Metrics

Benchmarked on 255 stratified dataset clips (up to 5 clips per sign across all categories) re-encoded to 640x480 WebM via ffmpeg:

| Metric | Baseline (Pre-Fix) | Post-Fix (Production Path) |
|---|---|---|
| **Top-1 Detected Accuracy** | 85.88% (noisy best-window) | 80.39% (strict $K=5$ consensus, 0.50 threshold) |
| **Mean Target Score** | 82.24% | 78.56% (valid window filtering) |
| **MediaPipe Processing (p50)** | 8,881.6 ms | 8,953.7 ms |
| **Total Evaluation Latency (p50)** | 9,458.0 ms | 10,293.8 ms |
| **Total Evaluation Latency (p95)** | 17,322.5 ms | 17,531.7 ms |

---

### 7.3 Model Weakness Sign Pairs (Needing Additional Training Data)

The following sign pairs exhibit structural similarity under landmark detection and represent candidate classes for collecting additional training videos:
1. `RELATIONS|mother` $\leftrightarrow$ `RELATIONS|father` (4 confusions)
2. `RELATIONS|woman` $\leftrightarrow$ `RELATIONS|she` (3 confusions)
3. `GREETINGS|please` $\leftrightarrow$ `BASIC_NEEDS|food` (2 confusions)
4. `RELATIONS|friend` $\leftrightarrow$ `RELATIONS|my` (2 confusions)
5. `RELATIONS|grandfather` $\leftrightarrow$ `RELATIONS|grandmother` (2 confusions)
6. `RELATIONS|he` $\leftrightarrow$ `RELATIONS|man` (2 confusions)
7. `BASIC_NEEDS|water` $\leftrightarrow$ `BASIC_NEEDS|rest` (1 confusion)
8. `EMERGENCY|accident` $\leftrightarrow$ `EMERGENCY|fire` (1 confusion)

---

### 7.4 Using `backend/debug_uploads` as Extra Training Data

With `DEBUG_SAVE_UPLOADS = True` in `config.py`, all submissions are preserved under:
```
app/backend/debug_uploads/<category>/<target_sign>/<timestamp>_<score>.webm
app/backend/debug_uploads/<category>/<target_sign>/<timestamp>_<score>.json
```
- Each `.webm` contains the exact browser recording.
- Each `.json` contains metadata including target sign, score, detected sign, full prediction vectors, and mirrored alternative scores.
- To incorporate into training data:
  1. Inspect the recorded clips in `app/backend/debug_uploads/`.
  2. For clips where the sign was correctly executed, convert `.webm` to `.mp4` using ffmpeg:
     ```bash
     ffmpeg -i input.webm -c:v libx264 -pix_fmt bgr24 output.mp4
     ```
  3. Move the verified `.mp4` files into `dataset/<CATEGORY>/<sign>/`.
  4. Re-run `1_extract_keypoints.py` and your training pipeline.
