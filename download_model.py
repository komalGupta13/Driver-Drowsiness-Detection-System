import urllib.request
import bz2
import os

# 1. URL jahan file rakhi hai
url = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"

# 2. Paths set karein
# Hum scripts folder mein hain, to 'models' folder tak pahunchne ka path
model_folder = os.path.join("..", "models")
compressed_file = os.path.join(model_folder, "shape_predictor_68_face_landmarks.dat.bz2")
final_file = os.path.join(model_folder, "shape_predictor_68_face_landmarks.dat")

# Check karein ki 'models' folder hai ya nahi
if not os.path.exists(model_folder):
    os.makedirs(model_folder)

print(f"Downloading starting... (Size approx 60MB)")
print("Please wait...")

# 3. Download karein
try:
    urllib.request.urlretrieve(url, compressed_file)
    print("Download Complete! Ab extract kar raha hoon...")

    # 4. Extract (Unzip) karein
    with bz2.BZ2File(compressed_file) as fr, open(final_file, 'wb') as fw:
        fw.write(fr.read())
    
    # Compressed file delete kar dein taaki jagah bache
    os.remove(compressed_file)
    
    print(f"SUCCESS! File yahan save ho gayi hai: {final_file}")

except Exception as e:
    print(f"Error aa gaya: {e}")