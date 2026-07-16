import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

# --- 1. Load the Data ---
# Load the CSV file created in Phase 2
try:
    data = pd.read_csv('data.csv')
except FileNotFoundError:
    print("Error: data.csv not found.")
    print("Please run create_data.py first to collect data.")
    exit()

if data.empty:
    print("Error: data.csv is empty.")
    print("Please collect more data using create_data.py.")
    exit()

print(f"Loaded {len(data)} samples from data.csv")

# --- 2. Prepare the Data ---
# 'X' (features) contains all the coordinate columns (x0, y0, x1, y1, ...)
# 'y' (labels) contains the 'label' column (A, B, C, ...)
X = data.drop('label', axis=1)  # All columns EXCEPT 'label'
y = data['label']              # Only the 'label' column

# --- 3. Split the Data ---
# We split our data into two parts:
# - Training data (80%): The model learns from this.
# - Testing data (20%): We use this to check how accurate the model is.
# random_state=42 ensures we get the same split every time, for consistency.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Using {len(X_train)} samples for training and {len(X_test)} for testing.")

# --- 4. Train the Model ---
# We're using a "Random Forest Classifier". It's a powerful and reliable
# model that works well for this kind of task.
model = RandomForestClassifier(n_estimators=100, random_state=42)

print("Training the model...")
model.fit(X_train, y_train)
print("Model training complete!")

# --- 5. Test the Model ---
# Now we test the model's accuracy on the 20% of data it has *never* seen.
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("--- Model Performance ---")
print(f"Accuracy: {accuracy * 100:.2f}%")
print("This score shows how often the model correctly predicted the letter from the test data.")

# --- 6. Save the Model ---
# Finally, we save the trained model to a file using 'pickle'.
# Our main app will load this file to make real-time predictions.
model_filename = 'isl_model.pkl'
with open(model_filename, 'wb') as f:
    pickle.dump(model, f)

print(f"\nSuccessfully trained and saved the model to {model_filename}")