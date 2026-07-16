import cv2
import mediapipe as mp
import csv
import os
import numpy as np

# --- Setup ---
# 1. Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,  # We only want to detect one hand
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# 2. Setup CSV file
csv_file_path = 'data.csv'
file_exists = os.path.exists(csv_file_path)

# Define the headers for our CSV file
# We will have 'label' (like 'A', 'B') and then 42 data points:
# 21 (x, y) coordinates, all normalized (relative to the wrist)
headers = ['label']
for i in range(21):
    headers += [f'x{i}', f'y{i}']

# Open the CSV file in 'append' mode
# This lets us add new data every time we run the script
with open(csv_file_path, 'a', newline='') as f:
    writer = csv.writer(f)
    # If the file is new, write the header row
    if not file_exists:
        writer.writerow(headers)

# 3. Start Webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

current_label = 'A'  # Start by collecting data for 'A'
print(f"--- Starting Data Collection ---")
print(f"Press the key for the letter you are signing.")
print(f"Press 'q' to quit.")
print(f"Current Letter: {current_label}")

# --- Main Loop ---
while cap.isOpened():
    # Read a frame from the webcam
    success, frame = cap.read()
    if not success:
        print("Ignoring empty camera frame.")
        continue

    # Flip the frame horizontally (like a mirror)
    frame = cv2.flip(frame, 1)
    
    # Convert the frame from BGR (OpenCV format) to RGB (MediaPipe format)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Process the frame to find hand landmarks
    results = hands.process(frame_rgb)

    # --- Landmark Processing ---
    if results.multi_hand_landmarks:
        # We'll just use the first hand found
        hand_landmarks = results.multi_hand_landmarks[0]
        
        # Draw the hand landmarks on the frame (for visualization)
        mp_drawing.draw_landmarks(
            frame, 
            hand_landmarks, 
            mp_hands.HAND_CONNECTIONS
        )

        # --- Data Normalization (The "Magic") ---
        # We get the coordinates of the wrist (landmark 0)
        wrist_landmark = hand_landmarks.landmark[0]
        wrist_x = wrist_landmark.x
        wrist_y = wrist_landmark.y
        
        # Create a list to hold the normalized coordinates
        normalized_landmarks = []
        for landmark in hand_landmarks.landmark:
            # Calculate coordinates relative to the wrist
            normalized_x = landmark.x - wrist_x
            normalized_y = landmark.y - wrist_y
            normalized_landmarks.extend([normalized_x, normalized_y])
        
        # ---------------------------------------------

        # --- Key Press Handling ---
        key = cv2.waitKey(10) & 0xFF

        if key == ord('q'):
            # Quit the program
            break
        elif 97 <= key <= 122:  # Check if key is a lowercase letter (a-z)
            # Change the current label
            current_label = chr(key).upper()
            print(f"Current Letter changed to: {current_label}")
        elif key == ord(' '):  # Press 'spacebar' to save the data
            # Save the data to the CSV
            with open(csv_file_path, 'a', newline='') as f:
                writer = csv.writer(f)
                # The row is the label + all 42 normalized coordinates
                writer.writerow([current_label] + normalized_landmarks)
            print(f"Saved data for label: {current_label}")

    # Display the frame
    cv2.imshow('ISL Data Collection', frame)
    # Add a check for 'q' again in case no hand is detected
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

# --- Cleanup ---
cap.release()
cv2.destroyAllWindows()
hands.close()
print("--- Data Collection Finished ---")