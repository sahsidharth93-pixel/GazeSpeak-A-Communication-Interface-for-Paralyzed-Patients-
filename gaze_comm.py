import time
import cv2
import numpy as np
from collections import deque

try:
    import mediapipe as mp
except Exception as e:
    raise SystemExit("Install mediapipe first: pip install mediapipe") from e

try:
    import pyttsx3
    TTS_AVAILABLE = True
except Exception:
    TTS_AVAILABLE = False

# ---------------- Keyboard layout ----------------

KEY_ROWS = [
    list("ABCDEF"),
    list("GHIJKL"),
    list("MNOPQR"),
    list("STUVWX"),
    ["Y", "Z", "SPACE", "BACK", "CLEAR"],
    ["SPEAK", "DONE"]
]

WINDOW_NAME = "GazeSpeak (CC0 Prototype)"
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Scan speeds (seconds)
ROW_SCAN_PERIOD = 1.0
COL_SCAN_PERIOD = 0.8

# Blink timing thresholds (seconds) — adjust per user
SHORT_BLINK_MIN = 0.12
SHORT_BLINK_MAX = 0.30
LONG_BLINK_MIN  = 0.35

# Eye Aspect Ratio thresholds (closed/open hysteresis)
EAR_CLOSE_THRESH = 0.20
EAR_OPEN_THRESH  = 0.26

# MediaPipe eye landmark indices (6-point EAR)
LEFT_EYE_IDX  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

def eye_aspect_ratio(landmarks, idxs, image_w, image_h):
    pts = np.array([(landmarks[i].x * image_w, landmarks[i].y * image_h) for i in idxs], dtype=np.float32)
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    h  = np.linalg.norm(pts[0] - pts[3])
    return (v1 + v2) / (2.0 * h + 1e-6)

class BlinkState:
    OPEN = 0
    CLOSED = 1

class BlinkDetector:
    def __init__(self):
        self.state = BlinkState.OPEN
        self.closed_since = None
        self.short_blinks = 0
        self.long_blinks = 0
        self.history = deque(maxlen=180)

    def update(self, ear):
        now = time.time()
        events = []
        if self.state == BlinkState.OPEN:
            if ear < EAR_CLOSE_THRESH:
                self.state = BlinkState.CLOSED
                self.closed_since = now
        else:  # CLOSED
            if ear > EAR_OPEN_THRESH:
                self.state = BlinkState.OPEN
                dur = now - (self.closed_since or now)
                self.closed_since = None
                if SHORT_BLINK_MIN <= dur <= SHORT_BLINK_MAX:
                    events.append(("short_blink", dur))
                    self.short_blinks += 1
                elif dur >= LONG_BLINK_MIN:
                    events.append(("long_blink", dur))
                    self.long_blinks += 1
        self.history.append((now, ear, self.state))
        return events

class RowColScanner:
    def __init__(self):
        self.phase = "row"
        self.row_idx = 0
        self.col_idx = 0
        self.text = ""
        self.last_advance = time.time()

    def reset(self):
        self.phase = "row"
        self.col_idx = 0
        self.last_advance = time.time()

    def step(self):
        now = time.time()
        if self.phase == "row":
            if now - self.last_advance >= ROW_SCAN_PERIOD:
                self.row_idx = (self.row_idx + 1) % len(KEY_ROWS)
                self.last_advance = now
        else:
            row = KEY_ROWS[self.row_idx]
            if row and (now - self.last_advance >= COL_SCAN_PERIOD):
                self.col_idx = (self.col_idx + 1) % len(row)
                self.last_advance = now

    def select(self):
        if self.phase == "row":
            self.phase = "col"
            self.col_idx = 0
            self.last_advance = time.time()
            return None
        key = KEY_ROWS[self.row_idx][self.col_idx]
        self.apply_key(key)
        self.reset()
        return key

    def short_action(self):
        # quick backspace
        self.text = self.text[:-1]

    def apply_key(self, key):
        if key == "SPACE":
            self.text += " "
        elif key == "BACK":
            self.text = self.text[:-1]
        elif key == "CLEAR":
            self.text = ""
        elif key == "SPEAK":
            if TTS_AVAILABLE and self.text.strip():
                engine = pyttsx3.init()
                engine.say(self.text.strip())
                engine.runAndWait()
        elif key == "DONE":
            if TTS_AVAILABLE and self.text.strip():
                engine = pyttsx3.init()
                engine.say(self.text.strip())
                engine.runAndWait()
            self.text = ""
        else:
            self.text += key

def draw_keyboard(img, scanner):
    h, w = img.shape[:2]
    kb_top = int(h * 0.55)
    pad = 10
    row_h = max(1, (h - kb_top - pad) // len(KEY_ROWS))
    overlay = img.copy()

    for r, row in enumerate(KEY_ROWS):
        y0 = kb_top + r * row_h + pad
        if not row: 
            continue
        col_w = (w - 2 * pad) // len(row)
        for c, key in enumerate(row):
            x0 = pad + c * col_w
            x1 = x0 + col_w - 6
            y1 = y0 + row_h - 6

            th = 2
            if scanner.phase == "row" and r == scanner.row_idx:
                th = 4
            if scanner.phase == "col" and r == scanner.row_idx and c == scanner.col_idx:
                th = 6

            cv2.rectangle(overlay, (x0, y0), (x1, y1), (255, 255, 255), th)
            (tw, th_text), _ = cv2.getTextSize(key, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cx = x0 + (col_w - tw) // 2
            cy = y0 + (row_h + th_text) // 2
            cv2.putText(overlay, key, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)

    # Text area
    cv2.rectangle(overlay, (pad, int(h*0.08)), (w - pad, int(h*0.20)), (255,255,255), 2)
    cv2.putText(overlay, "Text: " + scanner.text[-60:], (pad+8, int(h*0.16)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)

def draw_status(img, ear, blink, fps):
    cv2.putText(img, f"EAR: {ear:.3f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    cv2.putText(img, f"BlinkState: {'CLOSED' if blink.state==1 else 'OPEN'}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    cv2.putText(img, f"Short: {blink.short_blinks}  Long: {blink.long_blinks}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    cv2.putText(img, "Short blink=Backspace | Long blink=Select | Esc to quit", (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
    cv2.putText(img, f"FPS: {fps:.1f}", (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Webcam not found.")

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        refine_landmarks=True,
        max_num_faces=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    blink = BlinkDetector()
    scanner = RowColScanner()

    last = time.time()
    frame_count = 0
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = face_mesh.process(rgb)

        ear_val = 0.3
        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            ear_l = eye_aspect_ratio(lm, LEFT_EYE_IDX, w, h)
            ear_r = eye_aspect_ratio(lm, RIGHT_EYE_IDX, w, h)
            ear_val = (ear_l + ear_r) / 2.0

        events = blink.update(ear_val)
        for ev, dur in events:
            if ev == "short_blink":
                scanner.short_action()
            elif ev == "long_blink":
                scanner.select()

        scanner.step()
        draw_keyboard(frame, scanner)
        frame_count += 1
        now = time.time()
        if now - last >= 1.0:
            fps = frame_count / (now - last)
            frame_count = 0
            last = now
        draw_status(frame, ear_val, blink, fps)

        cv2.imshow(WINDOW_NAME, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
