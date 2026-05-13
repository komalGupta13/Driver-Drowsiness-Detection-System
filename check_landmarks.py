import cv2
import dlib
import numpy as np

# --- SETTINGS ---
# Yahan apni "shape_predictor_68_face_landmarks.dat" file ka path likhein
PREDICTOR_PATH = "shape_predictor_68_face_landmarks.dat"

# Yahan apni photo ka naam likhein (Jisme YAWN galat detect ho raha tha)
IMAGE_PATH = "image_9dc618.jpg" 
# Agar webcam use karna hai, toh niche instructions dekhein

# --- INITIALIZE ---
detector = dlib.get_frontal_face_detector()
try:
    predictor = dlib.shape_predictor(PREDICTOR_PATH)
except RuntimeError:
    print(f"ERROR: '{PREDICTOR_PATH}' file nahi mili. Please download karein.")
    exit()

# --- LOAD IMAGE ---
img = cv2.imread(IMAGE_PATH)

if img is None:
    print(f"ERROR: '{IMAGE_PATH}' photo nahi mili. Path check karein.")
    exit()

# Resize image (agar bahut badi hai toh)
img = cv2.resize(img, (800, 600))
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# --- DETECT FACES ---
rects = detector(gray, 1)
print(f"Number of faces detected: {len(rects)}")

for (i, rect) in enumerate(rects):
    shape = predictor(gray, rect)
    shape = np.array([[p.x, p.y] for p in shape.parts()])

    # Loop over the (x, y) coordinates for the facial landmarks
    # and draw them on the image
    for (name, (i, j)) in enumerate(shape):
        # Draw the circle (DOT)
        cv2.circle(img, (i, j), 2, (0, 255, 0), -1)
        
        # Draw the number (Taaki aapko pata chale kaunsa point number hai)
        # Sirf Lip points (48-68) par number likhenge taaki safai rahe
        if name >= 48: 
            cv2.putText(img, str(name), (i - 10, j - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 255), 1)

# --- SHOW OUTPUT ---
cv2.imshow("Landmark Check", img)
cv2.waitKey(0) # Press any key to close
cv2.destroyAllWindows()