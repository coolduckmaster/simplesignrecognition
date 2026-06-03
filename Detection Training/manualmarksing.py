import cv2
import mediapipe as mp
import csv
import os

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

csv_filename = "custom_landmarks.csv"

if not os.path.exists(csv_filename):
    with open(csv_filename, mode='w', newline='') as f:
        writer = csv.writer(f)
        headers = ['label'] + [f'{axis}_{i}' for i in range(21) for axis in ['x', 'y']]
        writer.writerow(headers)

print("Starting webcam data collector...")
print("Instructions: Hold a hand sign and press its corresponding letter key on your keyboard to save a sample.")
print("Press 'ESC' to exit.")

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
        
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)
    
    current_coords = None
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
           
            base_x = hand_landmarks.landmark[0].x
            base_y = hand_landmarks.landmark[0].y
            
            current_coords = []
            for lm in hand_landmarks.landmark:
                current_coords.append(lm.x - base_x)
                current_coords.append(lm.y - base_y)

   
    cv2.putText(frame, "Hold sign & press key (A-Z)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("Custom Data Collector", frame)
    
    key = cv2.waitKey(1) & 0xFF
    
    
    if key == 27:
        break
    
    elif 97 <= key <= 122 or 65 <= key <= 90:  # A-Z or a-z
        letter_pressed = chr(key).upper()
        
        if current_coords is not None:
           
            label_idx = ord(letter_pressed) - ord('A')
            
            with open(csv_filename, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([label_idx] + current_coords)
                
            print(f" Saved sample for Letter: {letter_pressed} (Label index: {label_idx})")
        else:
            print("ERROR: Hand not detected by MediaPipe! Move closer/adjust lighting.")

cap.release()
cv2.destroyAllWindows()
print("Data collection closed.")