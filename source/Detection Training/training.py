#Current accuracy is 88.10% with custom landmarks.
import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

print("Loading your newly extracted landmarks")
df = pd.concat([pd.read_csv('mnist_hand_landmarks.csv'), pd.read_csv('mnist_hand_landmarks2.csv'), pd.read_csv('custom_landmarks.csv')], ignore_index=True)

X = df.drop('label', axis=1).values
y = df['label'].values

print(f"Found {X.shape[0]} valid hand samples.")
    
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training the Random Forest model")
model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
score = accuracy_score(y_test, y_pred) * 100 
print(f"Success! Validation Accuracy: {score:.2f}%")

with open('signdetection.p', 'wb') as f:
    pickle.dump({'model': model}, f)
print("Model successfully saved as 'signdetection.p'!")