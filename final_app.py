import tkinter as tk
from tkinter import font
import cv2
import mediapipe as mp
import numpy as np
import os
from tensorflow.keras.models import load_model
from PIL import Image, ImageTk
import time

# --- 1. Load Model and Global Assets ---
try:
    model = load_model('isl_dynamic_model.h5')
except Exception as e:
    print(f"Error loading model: {e}")
    print("Please run train_v2.py to create the model.")
    exit()

DATA_PATH = os.path.join('data_v2')
VIDEO_PATH = os.path.join('sign_videos')
try:
    words = np.array([folder for folder in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH, folder))])
    words.sort()
except FileNotFoundError:
    print("Error: data_v2 folder not found.")
    exit()

print(f"Model and words loaded. Recognizing: {words}")

# --- 2. Setup MediaPipe ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# --- 3. Helper Function for Landmarks ---
def get_landmarks(results):
    all_hand_data = []
    if results.multi_hand_landmarks:
        num_hands = len(results.multi_hand_landmarks)
        hand1_landmarks = results.multi_hand_landmarks[0]
        wrist_x = hand1_landmarks.landmark[0].x
        wrist_y = hand1_landmarks.landmark[0].y
        for landmark in hand1_landmarks.landmark:
            all_hand_data.extend([landmark.x - wrist_x, landmark.y - wrist_y])
        if num_hands == 2:
            hand2_landmarks = results.multi_hand_landmarks[1]
            for landmark in hand2_landmarks.landmark:
                all_hand_data.extend([landmark.x - wrist_x, landmark.y - wrist_y])
        else:
            all_hand_data.extend([0.0] * 42)
        return np.array(all_hand_data)
    else:
        return np.array([0.0] * 84)

# --- 4. Main Application Class ---
class SignLanguageApp:
    def __init__(self, root_window):
        self.root = root_window
        self.root.title("ISL Translator")
        self.root.configure(bg='#2c3e50')
        
        # --- App Styling ---
        self.title_font = font.Font(family="Helvetica", size=18, weight="bold")
        self.label_font = font.Font(family="Helvetica", size=12)
        self.button_font = font.Font(family="Helvetica", size=12, weight="bold")
        self.bg_color = '#2c3e50'
        self.text_color = '#ecf0f1'
        self.panel_bg = '#34495e'
        self.button_color = '#2980b9'
        self.button_active_color = '#3498db'

        # --- Global Variables ---
        self.sequence = []
        self.current_prediction = "..."
        self.confidence_threshold = 0.8
        self.sequence_length = 30
        self.video_playing = False # To prevent video overlap

        # --- Create Main Layout (Two Frames) ---
        self.left_frame = tk.Frame(self.root, bg=self.panel_bg, padx=10, pady=10)
        self.left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.right_frame = tk.Frame(self.root, bg=self.panel_bg, padx=10, pady=10)
        self.right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        # --- 5. Left Frame: Sign-to-Text (Webcam) ---
        self.s2t_title = tk.Label(self.left_frame, text="Sign-to-Text", font=self.title_font, bg=self.panel_bg, fg=self.text_color)
        self.s2t_title.pack(pady=10)
        
        self.webcam_label = tk.Label(self.left_frame, bg='black')
        self.webcam_label.pack(fill=tk.BOTH, expand=True)
        
        self.prediction_label = tk.Label(self.left_frame, text="...", font=self.title_font, bg=self.panel_bg, fg=self.text_color)
        self.prediction_label.pack(pady=20)
        
        # --- 6. Right Frame: Text-to-Sign (Video) ---
        self.t2s_title = tk.Label(self.right_frame, text="Text-to-Sign", font=self.title_font, bg=self.panel_bg, fg=self.text_color)
        self.t2s_title.pack(pady=10)
        
        self.video_label = tk.Label(self.right_frame, bg='black')
        self.video_label.pack(fill=tk.BOTH, expand=True)
        
        self.entry_frame = tk.Frame(self.right_frame, bg=self.panel_bg)
        self.entry_frame.pack(pady=20, fill=tk.X)
        
        self.text_entry_label = tk.Label(self.entry_frame, text="Enter text:", font=self.label_font, bg=self.panel_bg, fg=self.text_color)
        self.text_entry_label.pack(side=tk.LEFT, padx=5)
        
        self.text_entry = tk.Entry(self.entry_frame, font=self.label_font, width=30)
        self.text_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        
        self.translate_button = tk.Button(self.entry_frame, text="Translate", font=self.button_font, bg=self.button_color, fg=self.text_color,
                                          activebackground=self.button_active_color, command=self.start_video_translation)
        self.translate_button.pack(side=tk.LEFT, padx=5)

        # --- 7. Start the Webcam and App ---
        self.cap_webcam = cv2.VideoCapture(1)
        if not self.cap_webcam.isOpened():
            print("Error: Could not open webcam.")
            return
            
        self.update_webcam_feed()
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    # --- 8. Webcam and Prediction Logic ---
    def update_webcam_feed(self):
        ret, frame = self.cap_webcam.read()
        if not ret:
            self.root.after(10, self.update_webcam_feed)
            return
        
        frame = cv2.resize(frame, (640, 480))
        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            for hand in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
        
        # Prediction logic
        landmarks = get_landmarks(results)
        self.sequence.append(landmarks)
        self.sequence = self.sequence[-self.sequence_length:]
        
        if len(self.sequence) == self.sequence_length:
            try:
                input_data = np.expand_dims(np.array(self.sequence), axis=0)
                prediction_probs = model.predict(input_data)[0]
                top_prediction_index = np.argmax(prediction_probs)
                confidence = prediction_probs[top_prediction_index]
                
                if confidence > self.confidence_threshold:
                    self.current_prediction = words[top_prediction_index]
                else:
                    self.current_prediction = "..."
            except Exception as e:
                self.current_prediction = "..."
        
        self.prediction_label.config(text=self.current_prediction)
        
        # Convert frame for Tkinter
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        imgtk = ImageTk.PhotoImage(image=img)
        self.webcam_label.imgtk = imgtk
        self.webcam_label.config(image=imgtk)
        
        # Repeat this function
        self.root.after(10, self.update_webcam_feed)

    # --- 9. Text-to-Sign Video Logic ---
    def start_video_translation(self):
        if self.video_playing:
            print("Already playing a video.")
            return
        # This is the FIXED line
        text = self.text_entry.get().strip()
        if not text:
            return
            
        # Split text by space, and handle our special underscore cases
        # This is the FIXED line
        words_to_play = text.split(' ')
        # This will store valid video paths
        self.video_queue = [] 
        
        for word in words_to_play:
            if word in words: # Check if it's a word we have a video for
                video_file = os.path.join(VIDEO_PATH, f"{word}.mp4") # Assuming .mp4, change if needed
                if os.path.exists(video_file):
                    self.video_queue.append(video_file)
                else:
                    print(f"Warning: Video file not found: {video_file}")
            
        if self.video_queue:
            self.video_playing = True
            self.translate_button.config(state=tk.DISABLED, text="Playing...")
            self.play_next_video()
        else:
            print(f"No valid videos found for: {text}")

    def play_next_video(self):
        if not self.video_queue:
            # We are done!
            self.video_playing = False
            self.translate_button.config(state=tk.NORMAL, text="Translate")
            # Clear the video screen
            self.video_label.config(image='')
            return

        # Get the next video and open it
        video_path = self.video_queue.pop(0)
        self.cap_video = cv2.VideoCapture(video_path)
        if not self.cap_video.isOpened():
            print(f"Error: Could not open video file {video_path}")
            self.play_next_video() # Try the next one
            return
            
        self.update_video_frame()

    def update_video_frame(self):
        ret, frame = self.cap_video.read()
        if ret:
            # Resize frame to fit the label (optional, but good)
            frame = cv2.resize(frame, (640, 480))
            
            # Convert frame for Tkinter
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.config(image=imgtk)
            
            # Play at ~30 FPS
            self.root.after(33, self.update_video_frame) 
        else:
            # Video finished, release it and play the next one
            self.cap_video.release()
            self.play_next_video()

    # --- 10. Cleanup ---
    def on_closing(self):
        print("Closing application...")
        # Stop all loops
        self.root.after_cancel(self.update_webcam_feed)
        
        # Release resources
        self.cap_webcam.release()
        if hasattr(self, 'cap_video') and self.cap_video.isOpened():
            self.cap_video.release()
            
        hands.close()
        self.root.destroy()


# --- 11. Run the Application ---
if __name__ == "__main__":
    root = tk.Tk()
    app = SignLanguageApp(root)
    root.mainloop()