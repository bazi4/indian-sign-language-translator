import numpy as np
import os
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import TensorBoard

# --- 1. Load Constants and Data ---
DATA_PATH = os.path.join('data_v2')
if not os.path.exists(DATA_PATH):
    print("Error: data_v2 folder not found.")
    print("Please run create_data_v2.py first to collect data.")
    exit()

# Get the list of words from the folder names
words = np.array([folder for folder in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH, folder))])
if len(words) == 0:
    print("Error: No data folders found in data_v2.")
    print("Please collect data first.")
    exit()

# Create a mapping from word to number (e.g., 'A': 0, 'B': 1)
label_map = {label: num for num, label in enumerate(words)}
print(f"Found {len(words)} signs: {label_map}")

# Load the data
sequences, labels = [], []
num_sequences = 30  # Same as in create_data_v2.py
sequence_length = 30 # Same as in create_data_v2.py
num_features = 84   # 2 hands * 21 landmarks * 2 coords (x,y)

for word in words:
    word_path = os.path.join(DATA_PATH, word)
    for sequence in range(num_sequences):
        file_path = os.path.join(word_path, f"{sequence}.npy")
        if os.path.exists(file_path):
            res = np.load(file_path)
            # Ensure the sequence has the correct shape
            if res.shape == (sequence_length, num_features):
                sequences.append(res)
                labels.append(label_map[word])
            else:
                print(f"Skipping {file_path}: incorrect shape {res.shape}")
        else:
            print(f"Warning: Missing file {file_path}")

if len(sequences) == 0:
    print("Error: No valid data loaded. Was data collection successful?")
    exit()

print(f"Loaded {len(sequences)} sequences.")

X = np.array(sequences)
y = to_categorical(labels).astype(int) # One-hot encode the labels

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2) # 20% for testing

print(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples.")

# --- 2. Build the LSTM Model ---
model = Sequential()
# Input layer: shape is (30, 84) - 30 frames, 84 features each
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(sequence_length, num_features)))
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(LSTM(64, return_sequences=False, activation='relu')) # False, as it's the last LSTM layer
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
# Output layer: number of units = number of words
model.add(Dense(words.shape[0], activation='softmax')) 

# Compile the model
model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])
model.summary()

# --- 3. Train the Model ---
print("\n--- Training Model ---")
# An "epoch" is one full pass through the training data
# This will take some time.
model.fit(X_train, y_train, epochs=100, validation_data=(X_test, y_test))

# --- 4. Save the Model ---
model.save('isl_dynamic_model.h5')
print("--- Model saved as 'isl_dynamic_model.h5' ---")