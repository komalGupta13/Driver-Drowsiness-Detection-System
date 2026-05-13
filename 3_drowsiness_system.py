import cv2
import mediapipe as mp
import pygame
import time
import math
import os

# -------- PATH SETUP --------
current_dir = os.path.dirname(os.path.abspath(__file__))
audio_dir   = os.path.join(current_dir, "..", "audio")
ALARM_PATH  = os.path.join(audio_dir, "alarm.wav")

# -------- AUDIO --------
pygame.mixer.init()
if os.path.exists(ALARM_PATH):
    pygame.mixer.music.load(ALARM_PATH)
    print("Alarm loaded!")
else:
    print("Warning: Alarm sound not found (audio/alarm.wav missing)")

# -------- MEDIAPIPE --------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    refine_landmarks=True,
    max_num_faces=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ------------------------------------------------
# GEOMETRY HELPERS
# ------------------------------------------------

def pdist(a, b):
    """Euclidean distance between two (x,y) points."""
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

def lm_pt(landmarks, idx, w, h):
    """Convert a MediaPipe landmark to pixel (x, y)."""
    return (landmarks[idx].x * w, landmarks[idx].y * h)

def calculate_ear(landmarks, ids, w, h):
    """
    Eye Aspect Ratio (Soukupova & Cech formula).
    ids = [p1(inner corner), p2(top-outer), p3(top-inner),
           p4(outer corner), p5(bot-inner), p6(bot-outer)]
    EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
    Eyes CLOSED  → EAR is low (< threshold)
    Eyes OPEN    → EAR is higher (> threshold)
    """
    p = [lm_pt(landmarks, i, w, h) for i in ids]
    vert1  = pdist(p[1], p[5])
    vert2  = pdist(p[2], p[4])
    horiz  = pdist(p[0], p[3])
    if horiz == 0:
        return 0.0
    return (vert1 + vert2) / (2.0 * horiz)

def calculate_mar(landmarks, w, h):
    """
    Mouth Aspect Ratio.
    top=13, bottom=14, left-corner=78, right-corner=308
    MAR = vertical_dist / horizontal_dist
    YAWNING → MAR is high (> threshold)
    NORMAL  → MAR is low
    """
    top    = lm_pt(landmarks, 13,  w, h)
    bottom = lm_pt(landmarks, 14,  w, h)
    left   = lm_pt(landmarks, 78,  w, h)
    right  = lm_pt(landmarks, 308, w, h)
    vert   = pdist(top, bottom)
    horiz  = pdist(left, right)
    if horiz == 0:
        return 0.0
    return vert / horiz

def get_box(landmarks, ids, w, h, margin=12):
    """Bounding box around a set of landmark points."""
    xs = [landmarks[i].x * w for i in ids]
    ys = [landmarks[i].y * h for i in ids]
    return (int(min(xs)) - margin, int(min(ys)) - margin,
            int(max(xs)) + margin, int(max(ys)) + margin)

# ------------------------------------------------
# LANDMARK IDS
# ------------------------------------------------

# EAR order: inner, top-outer, top-inner, outer, bot-inner, bot-outer
LEFT_EYE_EAR  = [33,  160, 158, 133, 153, 144]
RIGHT_EYE_EAR = [362, 385, 387, 263, 373, 380]

# Full outline for drawing boxes
LEFT_EYE_BOX  = [33,  133, 160, 159, 158, 144, 145, 153]
RIGHT_EYE_BOX = [362, 263, 387, 386, 385, 373, 374, 380]
MOUTH_BOX     = [13, 14, 78, 308]

# ------------------------------------------------
# THRESHOLDS  (tweak here if needed)
# ------------------------------------------------
EAR_THRESHOLD  = 0.22   # below → eyes closed
MAR_THRESHOLD  = 0.55   # above → yawning
SLEEP_SECONDS  = 1.5    # seconds eyes closed before SLEEP alert
YAWN_FRAMES    = 8      # consecutive frames yawning before YAWN alert

# ------------------------------------------------
# MAIN LOOP
# ------------------------------------------------
cap = cv2.VideoCapture(0)

closed_start = None
no_face_start = None
yawn_count   = 0

print("System Running... Press 'q' to quit.")
print(f"EAR threshold={EAR_THRESHOLD} | MAR threshold={MAR_THRESHOLD}")

ear = 0.0
mar = 0.0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    fh, fw, _ = frame.shape

    rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    is_drowsy   = False
    eyes_closed = False
    yawning     = False
    ear         = 0.0
    mar         = 0.0

    if results.multi_face_landmarks:
        no_face_start = None  # Reset no-face timer
        lm = results.multi_face_landmarks[0].landmark

        # ---- Calculate EAR and MAR ----
        l_ear = calculate_ear(lm, LEFT_EYE_EAR,  fw, fh)
        r_ear = calculate_ear(lm, RIGHT_EYE_EAR, fw, fh)
        ear   = (l_ear + r_ear) / 2.0
        mar   = calculate_mar(lm, fw, fh)

        eyes_closed = ear < EAR_THRESHOLD
        yawning     = mar > MAR_THRESHOLD

        # ---- Draw Eye Boxes ----
        lbox      = get_box(lm, LEFT_EYE_BOX,  fw, fh)
        rbox      = get_box(lm, RIGHT_EYE_BOX, fw, fh)
        eye_color = (0, 0, 255) if eyes_closed else (0, 255, 0)
        cv2.rectangle(frame, lbox[:2], lbox[2:], eye_color, 2)
        cv2.rectangle(frame, rbox[:2], rbox[2:], eye_color, 2)

        # ---- Yawn Logic ----
        if yawning:
            yawn_count += 1
        else:
            yawn_count = 0

        if yawn_count > YAWN_FRAMES:
            mbox = get_box(lm, MOUTH_BOX, fw, fh)
            cv2.rectangle(frame, mbox[:2], mbox[2:], (0, 0, 255), 2)
            cv2.putText(frame, "YAWN ALERT", (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            is_drowsy = True

        # ---- Sleep Logic ----
        if eyes_closed:
            if closed_start is None:
                closed_start = time.time()
            elif time.time() - closed_start > SLEEP_SECONDS:
                cv2.putText(frame, "SLEEP DETECTED", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                is_drowsy = True
        else:
            closed_start = None   # reset timer when eyes open again

        # ---- Normal Text ----
        if not is_drowsy and not eyes_closed:
            cv2.putText(frame, "NORMAL", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    else:
        # ---- No Face Detected Logic ----
        if no_face_start is None:
            no_face_start = time.time()
        elif time.time() - no_face_start > 1.5:  # Trigger if no face for 1.5s
            cv2.putText(frame, "NO FACE DETECTED", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            is_drowsy = True
        
        # Reset eye timer
        closed_start = None

    # ---- Alarm (Now Outside of if results!) ----
    if is_drowsy:
        if not pygame.mixer.music.get_busy():
            try:
                pygame.mixer.music.play()
            except Exception:
                pass
    else:
        pygame.mixer.music.stop()

    # ---- Debug HUD (bottom of screen) ----
    cv2.putText(frame,
                f"EAR: {ear:.2f}  MAR: {mar:.2f}",
                (10, fh - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
