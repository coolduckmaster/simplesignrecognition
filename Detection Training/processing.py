#About an hour to complete 27000 
import numpy as np
import pandas as pd
import cv2
import mediapipe as mp
import csv

print("Loading sign_mnist_test.csv...")
df = pd.read_csv('sign_mnist_test.csv') 

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.05)

csv_filename = "mnist_hand_landmarks2.csv"
with open(csv_filename, mode='w', newline='') as f:
    writer = csv.writer(f)
    headers = ['label'] + [f'{axis}_{i}' for i in range(21) for axis in ['x', 'y']]
    writer.writerow(headers)

print("Scanning rows... This will take a few minutes to hours.")
saved_count = 0

for index, row in df.iterrows():
    if index >= 27455: 
        #       ^Increase or decrease data count (higher is longer yet more accurate, lower is faster but less accurate, 27455 is the full test set)
        break
        
    label = row['label']
    pixels = row.drop('label').values.astype(np.uint8)
    img_small = pixels.reshape(28, 28)
    img_large = cv2.resize(img_small, (560, 560), interpolation=cv2.INTER_CUBIC)
    rgb_img = cv2.cvtColor(img_large, cv2.COLOR_GRAY2RGB)
    
    results = hands.process(rgb_img)
    
    if results.multi_hand_landmarks: 
           for hand_landmarks in results.multi_hand_landmarks:
            base_x = hand_landmarks.landmark[0].x
            base_y = hand_landmarks.landmark[0].y
            
            coords = []
            for lm in hand_landmarks.landmark:
                coords.append(lm.x - base_x)
                coords.append(lm.y - base_y)
            
            with open(csv_filename, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([label] + coords)
            saved_count += 1

    if index % 1000 == 0:
        print(f" Checked {index} rows... Found {saved_count} normalized hands.")

print(f"Extraction finished. Found {saved_count} samples.")