import cv2
import os
import time
import mediapipe as mp

# --- CONFIG ---
DATA_DIR = "data"
CLASSES = {
    'o': 'eyes/Open',      
    'c': 'eyes/Closed',    
    'y': 'mouth/Yawning',  
    'n': 'mouth/Normal'    
}

for path in CLASSES.values():
    os.makedirs(os.path.join(DATA_DIR, path), exist_ok=True)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1)
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

LEFT_EYE_ID = [33, 133, 160, 159, 158, 144, 145, 153]
MOUTH_ID = [13, 14, 78, 308]

cap = cv2.VideoCapture(0)

def get_crop(frame, landmarks):
    h, w, _ = frame.shape
    xs = [landmarks[i].x * w for i in range(len(landmarks))]
    ys = [landmarks[i].y * h for i in range(len(landmarks))]
    pad = 10
    x1, x2 = int(min(xs))-pad, int(max(xs))+pad
    y1, y2 = int(min(ys))-pad, int(max(ys))+pad
    return frame[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]

print("--- FINAL DATA COLLECTOR ---")
print("Press: 'o'(Open), 'c'(Close), 'y'(Yawn), 'n'(Normal)")
print("Make sure to collect 150+ images for each!")

while True:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    
    # Copy frame for drawing (So we save CLEAN image)
    debug_frame = frame.copy()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    
    status = "Ready"
    
    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        
        # Draw on debug_frame ONLY
        mp_drawing.draw_landmarks(
            image=debug_frame,
            landmark_list=results.multi_face_landmarks[0],
            connections=mp_face_mesh.FACEMESH_TESSELATION,
            connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style())

        key = cv2.waitKey(1) & 0xFF
        save_path = None
        img_crop = None
        
        # Capture from ORIGINAL frame (Clean)
        if key == ord('o'):
            img_crop = get_crop(frame, [landmarks[i] for i in LEFT_EYE_ID])
            save_path = os.path.join(DATA_DIR, CLASSES['o'], f"{time.time()}.jpg")
            status = "Saved: OPEN"
        elif key == ord('c'):
            img_crop = get_crop(frame, [landmarks[i] for i in LEFT_EYE_ID])
            save_path = os.path.join(DATA_DIR, CLASSES['c'], f"{time.time()}.jpg")
            status = "Saved: CLOSED"
        elif key == ord('y'):
            img_crop = get_crop(frame, [landmarks[i] for i in MOUTH_ID])
            save_path = os.path.join(DATA_DIR, CLASSES['y'], f"{time.time()}.jpg")
            status = "Saved: YAWN"
        elif key == ord('n'):
            img_crop = get_crop(frame, [landmarks[i] for i in MOUTH_ID])
            save_path = os.path.join(DATA_DIR, CLASSES['n'], f"{time.time()}.jpg")
            status = "Saved: NORMAL"

        if save_path and img_crop is not None and img_crop.size > 0:
            cv2.imwrite(save_path, cv2.resize(img_crop, (24, 24)))
            cv2.putText(debug_frame, status, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            print(f"{status}")

    cv2.imshow("Collector", debug_frame)
    if cv2.waitKey(1) == ord('q'): break

cap.release()
cv2.destroyAllWindows()