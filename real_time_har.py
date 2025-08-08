
# Human Activity Recognition (HAR) System - A complete workflow
#
# This script provides a full pipeline for building a Human Activity
# Recognition system using a webcam, MediaPipe, and a simple neural network.
#
# The code is organized into three main functions:
# 1. collect_data(): Gathers pose landmarks from the webcam for a specified
#    activity and saves them to a CSV file.
# 2. train_model(): Loads the collected data, preprocesses it, trains a
#    Keras model, and saves the model, a label map, and the fitted scaler.
#    This function also generates the classification report you requested.
# 3. real_time_har(): Uses the saved model to perform real-time activity
#    prediction on the webcam feed, with a pose skeleton, an FPS counter,
#    and a text overlay showing the predicted activity.
#
# To run this script, you must install the following libraries:
# pip install opencv-python mediapipe scikit-learn pandas tensorflow numpy
#
# Usage:
# 1. Run the script and call `collect_data()` to create your dataset.
#    e.g., `collect_data()`
# 2. After collecting enough data, call `train_model()` to train the neural network.
#    e.g., `train_model()`
# 3. Finally, call `real_time_har()` to see the system in action.
#    e.g., `real_time_har()`
#
# ==============================================================================

import cv2
import mediapipe as mp
import csv
import os
import time
import pandas as pd
import numpy as np
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, MaxPooling1D, Flatten, Dropout
from sklearn.tree import DecisionTreeClassifier
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, Input
from keras.optimizers import Adam
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report


# --- Global setup for MediaPipe ---
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def collect_data(num_samples=100):
    """
    Function to collect pose landmark data and save it to a CSV file.
    
    Args:
        num_samples (int): The number of frames to capture for each activity.
    """
    print("-------------------- DATA COLLECTION --------------------")
    
    activity_label = input("Enter activity label (e.g., sitting, standing, walking): ").lower()
    
    # Define file paths
    data_folder = "har_data"
    os.makedirs(data_folder, exist_ok=True)
    file_path = os.path.join(data_folder, f"pose_data_{activity_label}.csv")

    # If file exists, ask the user if they want to overwrite or append
    if os.path.exists(file_path):
        overwrite = input(f"'{file_path}' already exists. Overwrite? (y/n): ")
        if overwrite.lower() != 'y':
            print("Aborting data collection.")
            return
        
    cap = cv2.VideoCapture(0)
    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        
        # Create a new file for this activity
        with open(file_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            
            # Write header row (landmark names + label)
            header = [f"{lm.name}_{coord}" for lm in mp_pose.PoseLandmark for coord in ['x', 'y', 'z', 'visibility']]
            header.append('label')
            writer.writerow(header)
            
            print(f"Collecting {num_samples} samples for '{activity_label}'. Press 'q' to stop.")
            
            sample_count = 0
            while cap.isOpened() and sample_count < num_samples:
                ret, frame = cap.read()
                if not ret:
                    break

                # Flip the frame horizontally for a more natural feel
                frame = cv2.flip(frame, 1)

                # Convert to RGB for MediaPipe
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image.flags.writeable = False

                # Process the image and get pose landmarks
                results = pose.process(image)
                image.flags.writeable = True

                # Convert back to BGR for OpenCV display
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

                # Draw landmarks on the frame
                if results.pose_landmarks:
                    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                    
                    # Extract keypoints and save to CSV
                    keypoints = []
                    for lm in results.pose_landmarks.landmark:
                        keypoints.extend([lm.x, lm.y, lm.z, lm.visibility])
                    
                    keypoints.append(activity_label)
                    writer.writerow(keypoints)
                    sample_count += 1

                # Display info on screen
                cv2.putText(image, f"Activity: {activity_label}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(image, f"Samples: {sample_count}/{num_samples}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.imshow("Pose Data Collection", image)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    
    cap.release()
    cv2.destroyAllWindows()
    print(f"Data collection for '{activity_label}' complete. Saved to '{file_path}'")


def train_model():
    """
    Loads collected data, trains a simple neural network, and saves the
    model, scaler, and label map.
    """
    print("\n-------------------- MODEL TRAINING --------------------")

    # Load all CSV files from har_data/
    all_files = [os.path.join("har_data", f) for f in os.listdir("har_data") if f.endswith(".csv")]

    valid_dataframes = []
    for f in all_files:
        try:
            df = pd.read_csv(f)
            if not df.empty:
                valid_dataframes.append(df)
            else:
                print(f"⚠️ Skipped empty file: {f}")
        except Exception as e:
            print(f"⚠️ Could not read file {f}: {e}")

    if not valid_dataframes:
        print("❌ No valid data found in CSV files.")
        return

    all_data = pd.concat(valid_dataframes, ignore_index=True)

    # ➕ Proceed with training using all_data...


    print(f"Loaded {len(all_data)} total samples.")
    
    # Separate features and labels
    X = all_data.iloc[:, :-1].values
    y = all_data.iloc[:, -1].values
    
    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    y_categorical = to_categorical(y_encoded)
    
    # Save label mapping for later use in real-time prediction
    model_folder = "har_model"
    os.makedirs(model_folder, exist_ok=True)
    label_map = dict(zip(le.classes_, range(len(le.classes_))))
    with open(os.path.join(model_folder, "label_map.json"), "w") as f:
        json.dump(label_map, f)
    print(f"Label map saved: {label_map}")

    # Preprocessing: Use StandardScaler to normalize data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Save the fitted scaler so it can be used for new data
    np.save(os.path.join(model_folder, "scaler.npy"), scaler.mean_)
    np.save(os.path.join(model_folder, "scaler_std.npy"), scaler.scale_)
    print("Fitted scaler saved.")
    
    # Train-test split for evaluation
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_categorical, test_size=0.2, random_state=42)
    
    # Build a simple sequential model
    model = Sequential([
        Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dense(y_categorical.shape[1], activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    # Train the model
    print("\nTraining model...")
    model.fit(X_train, y_train, epochs=25, batch_size=32, validation_data=(X_test, y_test), verbose=1)
    
    # Save the trained model
    model.save(os.path.join(model_folder, "pose_har_model.h5"))
    print("\nModel saved to 'har_model/pose_har_model.h5'")
    
    # Evaluate the model on the test set and print classification report
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)

    # Predict with CNN model
   # Predict with Neural Network model (CNN-style)
    y_pred_cnn = model.predict(X_test)
    y_pred_cnn = np.argmax(y_pred_cnn, axis=1)
 # Convert from one-hot to class index if needed
    # -------------------- RANDOM FOREST EVALUATION --------------------
    rf_model = RandomForestClassifier(n_estimators=5, max_depth=3, random_state=42)
    # Convert one-hot to label-encoded if necessary
    y_train_rf = np.argmax(y_train, axis=1)
    y_test_rf = np.argmax(y_test, axis=1)

# Train and predict
    rf_model = RandomForestClassifier(n_estimators=5, max_depth=3, random_state=42)
    rf_model.fit(X_train, y_train_rf)
    y_pred_rf = rf_model.predict(X_test)

# Evaluate
    rf_acc = accuracy_score(y_test_rf, y_pred_rf)

    print("\n-------------------- RANDOM FOREST EVALUATION --------------------")
    print(f"🌲 Random Forest Accuracy: {rf_acc:.4f}")
    print("Classification Report:\n", classification_report(y_test_rf, y_pred_rf, target_names=le.classes_))


    # Determine number of classes
    num_classes = y_train.shape[1]
    # Define CNN model (if not already defined)
    cnn_model = Sequential()

    cnn_model.add(Input(shape=(11, 12, 1)))

# First Conv Block
    cnn_model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
    cnn_model.add(BatchNormalization())
    cnn_model.add(MaxPooling2D(pool_size=(2, 1)))

# Second Conv Block
    cnn_model.add(Conv2D(128, (3, 3), activation='relu', padding='same'))
    cnn_model.add(BatchNormalization())
    cnn_model.add(MaxPooling2D(pool_size=(2, 1)))

# Dense Layers
    cnn_model.add(Flatten())
    cnn_model.add(Dense(128, activation='relu'))
    cnn_model.add(Dropout(0.4))
    cnn_model.add(Dense(num_classes, activation='softmax'))

    cnn_model.compile(optimizer=Adam(learning_rate=0.0001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    print("Original X_train shape:", X_train.shape)
        # Reshape input data for CNN: (samples, time steps, features)
    X_train_cnn = X_train.reshape(-1, 11, 12, 1)
    X_test_cnn = X_test.reshape(-1, 11, 12, 1)


# Train CNN model
    cnn_model.fit(X_train_cnn, y_train, epochs=15, batch_size=32, validation_split=0.1)



# Predict
    y_pred_cnn = np.argmax(cnn_model.predict(X_test_cnn), axis=1)
    y_true = np.argmax(y_test, axis=1)

# -------------------- CNN EVALUATION --------------------
    print("\n-------------------- CNN EVALUATION --------------------")
    print("\n✅ CNN Accuracy:", accuracy_score(y_true, y_pred_cnn))
    print("Classification Report:\n", classification_report(y_true, y_pred_cnn, target_names=le.classes_))
# Save model
    cnn_model.save("image_har_model.h5")
    # -------------------- DECISION TREE EVALUATION --------------------
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, np.argmax(y_train, axis=1))
    y_pred_dt = dt.predict(X_test)

    print("\n-------------------- DECISION TREE EVALUATION --------------------")
    print("🌳 Decision Tree Accuracy:", accuracy_score(y_true, y_pred_dt))
    print("Classification Report:\n", classification_report(y_true, y_pred_dt, target_names=le.classes_))
    # -------------------- SVM EVALUATION --------------------
   # Convert one-hot to label-encoded if needed
    y_train_svm = np.argmax(y_train, axis=1)
    y_test_svm = np.argmax(y_test, axis=1)
    #svm config
    svm_model = SVC(kernel='linear', C=0.01, random_state=42)
    svm_model.fit(X_train, y_train_svm)
    y_pred_svm = svm_model.predict(X_test)

# Evaluation
    svm_acc = accuracy_score(y_test_svm, y_pred_svm)

    print("\n-------------------- SVM EVALUATION --------------------")
    print(f"🧠 SVM Accuracy: {svm_acc:.4f}")
    print("Classification Report:\n", classification_report(y_test_svm, y_pred_svm, target_names=le.classes_))
    print("\n-------------------- TEST SET ACCURACY OUTPUT --------------------")
    print(f"✅ CNN Accuracy:            {accuracy_score(y_true, y_pred_cnn):.4f}")
    print(f"🌲 Random Forest Accuracy:  {accuracy_score(y_true, y_pred_rf):.4f}")
    print(f"🌳 Decision Tree Accuracy:  {accuracy_score(y_true, y_pred_dt):.4f}")
    print(f"🧠 SVM Accuracy:            {accuracy_score(y_true, y_pred_svm):.4f}")



def real_time_har():
    """
    Performs real-time activity recognition using a webcam, a pre-trained
    model, and a saved scaler.
    """
    print("\n-------------------- REAL-TIME HAR --------------------")
    
    model_folder = "har_model"
    model_path = os.path.join(model_folder, "pose_har_model.h5")
    label_map_path = os.path.join(model_folder, "label_map.json")
    scaler_mean_path = os.path.join(model_folder, "scaler.npy")
    scaler_std_path = os.path.join(model_folder, "scaler_std.npy")

    # Check if all necessary files exist
    if not all(os.path.exists(p) for p in [model_path, label_map_path, scaler_mean_path, scaler_std_path]):
        print("Required model files are missing. Please run `train_model()` first.")
        return

    # Load the trained model, label map, and fitted scaler
    print("Model loaded successfully.")
    model_path = r"C:\Users\GANESH\OneDrive\Desktop\gemini ai har\har_model\pose_har_model.h5"
    model = load_model(model_path)
    
    with open(label_map_path, "r") as f:
        label_map = json.load(f)
        reverse_map = {v: k for k, v in label_map.items()}
    
    scaler = StandardScaler()
    scaler.mean_ = np.load(scaler_mean_path)
    scaler.scale_ = np.load(scaler_std_path)
    
    # Start webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Webcam could not be opened. Please check your camera.")
        return
    print("Webcam started.")
    
    pTime = 0
    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        print("Press 'q' to quit.")
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                continue

            # Flip the frame for a more natural view
            frame = cv2.flip(frame, 1)

            # Convert the BGR image to RGB
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False

            # Process the image and get pose landmarks
            results = pose.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            # --- Pose Detection & Prediction ---
            predicted_activity = "No activity detected"
            
            if results.pose_landmarks:
                # Draw the pose landmarks and connections
                mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                
                # Extract keypoints from the detected pose
                keypoints = []
                for lm in results.pose_landmarks.landmark:
                    keypoints.extend([lm.x, lm.y, lm.z, lm.visibility])
                
                # Preprocess the input data (reshape and scale)
                X_input = np.array(keypoints).reshape(1, -1)
                # Use the saved scaler to transform the new data
                X_scaled = scaler.transform(X_input)
                
                # Make a prediction
                prediction_probs = model.predict(X_scaled, verbose=0)[0]
                activity_idx = np.argmax(prediction_probs)
                confidence = prediction_probs[activity_idx] * 100 
                # Map the predicted index back to the activity label
                predicted_activity = reverse_map[activity_idx]
                
                # Console output for prediction
                print(f"Extracted features shape: {X_input.shape}")
                print(f"Prediction: {predicted_activity}")
                print("-" * 20)
            
            # --- FPS / Performance Monitor ---
            cTime = time.time()
            fps = 1 / (cTime - pTime)
            pTime = cTime
            cv2.putText(image, f"FPS: {int(fps)}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2, cv2.LINE_AA)

            # --- Activity Prediction Overlay ---
            cv2.putText(image, f"Predicted Activity: {predicted_activity}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
            
            cv2.putText(image, f"Predicted Activity: {predicted_activity} ({confidence:.2f}%)", 
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

            
            # Display the final frame
            cv2.imshow("Real-Time HAR", image)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

# ==============================================================================
# Main execution block
#
# To use this script, uncomment the function you wish to run.
#
# First, run collect_data() for each activity you want to train.
# e.g., collect_data(num_samples=200)
# Then, run train_model() to train the network.
# e.g., train_model()
# Finally, run real_time_har() to see the live predictions.
# e.g., real_time_har()
# ==============================================================================

if __name__ == '__main__':
    # Uncomment the function you want to run
    
    # 1. To collect data for a new activity:
    # collect_data(num_samples=300)
    
    # 2. To train the model after collecting all data:
    # train_model()
    
    # 3. To run the real-time prediction:
    real_time_har()