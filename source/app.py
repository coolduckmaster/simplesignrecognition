#Thank you Github Copilot
import cv2
import mediapipe as mp
import pickle
import numpy as np
import os
import sys

print("Loading your trained brain...")

#def resource_path(relative_path):
    #try:     
      ##  base_path = sys._MEIPASS
    #except Exception:
      ##  base_path = os.path.abspath(".")
   # return os.path.join(base_path, relative_path)
#model_path = resource_path('signdetection.p')

#^^Helper functions for packing .exe file.

model_path = 'signdetection.p'
with open(model_path, 'rb') as f:
    model_data = pickle.load(f)
    model = model_data['model']

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False, 
    max_num_hands=1, 
    min_detection_confidence=0.5
)

# (Note: J and Z are excluded in the dataset since they require motion, so we won't be able to predict them with this model) 
labels = ['A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z']


print("Starting your webcam... Press 'q' to exit.")
cap = cv2.VideoCapture(0)

cv2.namedWindow("Sign detection live", cv2.WINDOW_NORMAL)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Camera error! Closing...")
        break
        
  
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape
    
 
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)
    
   
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
           
            base_x = hand_landmarks.landmark[0].x
            base_y = hand_landmarks.landmark[0].y
            
            coords = []
            for lm in hand_landmarks.landmark:
               
                coords.append(lm.x - base_x)
                coords.append(lm.y - base_y)
            
            input_features = np.array([coords])
            prediction_idx = model.predict(input_features)[0]     
            predicted_letter = labels[prediction_idx]
            
           
            cv2.putText(frame, f"Letter: {predicted_letter}", (50, 80), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)


    cv2.imshow("Sign detection live", frame)
    

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()












#Sethikun was here.