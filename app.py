import cv2
import mediapipe as mp
import pickle
import numpy as np

# --- 1. Load the Trained Model ---
model_filename = 'isl_model.pkl'
try:
    with open(model_filename, 'rb') as f:
        model = pickle.load(f)
    print(f"Loaded model from {model_filename}")
except FileNotFoundError:
    print(f"Error: Model file not found at {model_filename}")
    print("Please run train.py first to create the model.")
    exit()

# --- 2. Setup MediaPipe Hands ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# --- 3. Start Webcam ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("--- Real-Time ISL Translator Running ---")
print("Show a sign to the camera.")
print("Press 'q' to quit.")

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

    # --- Landmark Processing and Prediction ---
    if results.multi_hand_landmarks:
        # We'll just use the first hand found
        hand_landmarks = results.multi_hand_landmarks[0]
        
        # Draw the hand landmarks on the frame (for visualization)
        mp_drawing.draw_landmarks(
            frame, 
            hand_landmarks, 
            mp_hands.HAND_CONNECTIONS
        )

        # --- Data Normalization (MUST be same as in create_data.py) ---
        wrist_landmark = hand_landmarks.landmark[0]
        wrist_x = wrist_landmark.x
        wrist_y = wrist_landmark.y
        
        normalized_landmarks = []
        for landmark in hand_landmarks.landmark:
            normalized_x = landmark.x - wrist_x
            normalized_y = landmark.y - wrist_y
            normalized_landmarks.extend([normalized_x, normalized_y])
        
        # --- Make Prediction ---
        # The model expects a 2D array, so we wrap our landmarks in [ ]
        data_row = np.array(normalized_landmarks).reshape(1, -1)
        
        try:
            # Get the model's prediction
            prediction = model.predict(data_row)
            predicted_letter = prediction[0]
            
            # Get the probability of the prediction
            probabilities = model.predict_proba(data_row)
            confidence = np.max(probabilities) * 100

            # --- Display the Prediction on the Frame ---
            # Get bounding box for the text
            text = f"{predicted_letter} ({confidence:.2f}%)"
            
            # Put text on the screen
            cv2.putText(
                frame, 
                text, 
                (50, 50),  # Position
                cv2.FONT_HERSHEY_SIMPLEX, 
                1.5,  # Font scale
                (0, 255, 0),  # Color (Green)
                3,  # Thickness
                cv2.LINE_AA
            )
        except Exception as e:
            print(f"Error during prediction: {e}")
            # This can sometimes happen if a sign is very different
            # from what the model was trained on.

    # --- Display the Frame ---
    cv2.imshow('Real-Time ISL Translator', frame)

    # --- Quit ---
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

# --- Cleanup ---
cap.release()
cv2.destroyAllWindows()
hands.close()
print("--- Application Closed ---")