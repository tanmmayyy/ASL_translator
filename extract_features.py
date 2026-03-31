import os
import csv
import cv2
import mediapipe as mp
from tqdm import tqdm

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

DATASET_DIR = "data/asl_alphabet_train"
OUTPUT_CSV  = "landmarks.csv"

LETTERS = [chr(i) for i in range(65, 91)] + ["del", "nothing", "space"]

def extract_landmarks(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result  = hands.process(img_rgb)
    if not result.multi_hand_landmarks:
        return None
    lm = result.multi_hand_landmarks[0].landmark

    # Normalise: subtract wrist (landmark 0) so position is relative
    wx, wy, wz = lm[0].x, lm[0].y, lm[0].z
    coords = []
    for point in lm:
        coords.extend([point.x - wx, point.y - wy, point.z - wz])
    return coords   # 63 values (21 points × 3 axes)

with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    header = [f"{axis}{i}" for i in range(21) for axis in ("x","y","z")]
    writer.writerow(header + ["label"])

    for letter in LETTERS:
        folder = os.path.join(DATASET_DIR, letter)
        if not os.path.isdir(folder):
            continue
        images = os.listdir(folder)
        for img_name in tqdm(images, desc=f"Letter {letter}"):
            path   = os.path.join(folder, img_name)
            coords = extract_landmarks(path)
            if coords:
                writer.writerow(coords + [letter])

hands.close()
print(f"Done! Saved to {OUTPUT_CSV}")
