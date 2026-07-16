import cv2
import mediapipe as mp
import numpy as np
import os

# --- 1. Setup MediaPipe ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.85,
    min_tracking_confidence=0.7
)

# --- 2. Setup Folders and Constants ---
# Path for exported data, numpy arrays
DATA_PATH = os.path.join('data_v2')  # New folder for our data
if not os.path.exists(DATA_PATH):
    os.makedirs(DATA_PATH)

words = np.array(['E'])

# Thirty videos per word
num_sequences = 30
# Each video is 30 frames long
sequence_length = 30

# Create the folders for each word
for word in words:
    word_path = os.path.join(DATA_PATH, word)
    if not os.path.exists(word_path):
        os.makedirs(word_path)

print("Data folders created.")

# --- 3. Helper Function to Get Landmarks ---
def get_landmarks(results):
    all_hand_data = []
    
    if results.multi_hand_landmarks:
        num_hands = len(results.multi_hand_landmarks)
        
        # --- Process Hand 1 ---
        hand1_landmarks = results.multi_hand_landmarks[0]
        wrist_x = hand1_landmarks.landmark[0].x
        wrist_y = hand1_landmarks.landmark[0].y
        
        for landmark in hand1_landmarks.landmark:
            all_hand_data.extend([landmark.x - wrist_x, landmark.y - wrist_y])
            
        # --- Process Hand 2 (if it exists) ---
        if num_hands == 2:
            hand2_landmarks = results.multi_hand_landmarks[1]
            for landmark in hand2_landmarks.landmark:
                all_hand_data.extend([landmark.x - wrist_x, landmark.y - wrist_y])
        else:
            # Pad with 42 zeros if only one hand
            all_hand_data.extend([0.0] * 42)
            
        return np.array(all_hand_data)
    else:
        # Return 84 zeros if no hand is detected
        return np.array([0.0] * 84)

# --- 4. Main Collection Loop ---
cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Starting data collection...")

# Loop through words
for word in words:
    print(f"\n--- Collecting for WORD: '{word}' ---")
    
    # Loop through number of sequences (videos)
    for sequence in range(num_sequences):
        print(f"  Collecting sequence {sequence + 1} of {num_sequences} for '{word}'")
        
        # --- 1. Show "Get Ready" ---
        for frame_num in range(50): # Show "Get Ready" for 50 frames
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            
            # Show "Get Ready" text
            cv2.putText(frame, f"GET READY...", (100, 200), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, f"Signing: {word} | Video: {sequence + 1}", (15, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow('Data Collection', frame)
            cv2.waitKey(1)
        
        # --- 2. Show "START!" and Record ---
        # This list will hold the 30 frames of data
        sequence_data = []
        
        for frame_num in range(sequence_length):
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            results = hands.process(frame_rgb)
            
            # Draw landmarks
            if results.multi_hand_landmarks:
                for hand in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            
            # Show "Recording" text
            cv2.putText(frame, "RECORDING...", (100, 200), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, f"Signing: {word} | Video: {sequence + 1}", (15, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow('Data Collection', frame)
            
            # Get and save landmark data
            landmarks = get_landmarks(results)
            sequence_data.append(landmarks)
            
            cv2.waitKey(1) # This controls the frame rate

        # --- 3. Save the Sequence ---
        # `sequence_data` is now a list of 30 arrays, each with 84 numbers
        # We save it as a single .npy file
        
        file_path = os.path.join(DATA_PATH, word, str(sequence) + '.npy')
        np.save(file_path, np.array(sequence_data))
        print(f"  Saved sequence {sequence + 1} to {file_path}")

print("--- Data Collection Complete ---")
cap.release()
cv2.destroyAllWindows()
hands.close()