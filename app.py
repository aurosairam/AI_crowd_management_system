import streamlit as st
import cv2
from ultralytics import YOLO
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
import datetime
import time
import os
import numpy as np
import csv

# --- 1. Page Configuration ---
# Set the title, icon, and layout for the web page
st.set_page_config(
    page_title="Crowd Management System",
    page_icon="👮",
    layout="wide"
)

# --- 2. Helper Functions (AI Brain) ---

# This function converts an hour number (0-23) into a time of day
def get_time_of_day(hour):
    if 5 <= hour < 12:
        return 'Morning'
    elif 12 <= hour < 17:
        return 'Afternoon'
    elif 17 <= hour < 21:
        return 'Evening'
    else:
        return 'Night'

# This function loads data and trains the AI prediction model
# We use @st.cache_resource so the AI model doesn't retrain every time
@st.cache_resource
def train_prediction_model():
    print("Training AI 'Brain'...")
    try:
        # Tries to read the data log file
        df = pd.read_csv("crowd_log.csv")
        if df.empty:
            return None, None  # Return nothing if file is empty
    except FileNotFoundError:
        return None, None  # Return nothing if file doesn't exist

    # --- Data Cleaning ---
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    df['Day'] = df['Timestamp'].dt.day_name()
    df['Hour'] = df['Timestamp'].dt.hour
    df['Time'] = df['Hour'].apply(get_time_of_day)

    # Function to classify count into levels
    def get_crowd_level(count):
        if count < 5: return 'Low'
        elif 5 <= count < 20: return 'Medium'
        else: return 'High'
    df['Crowd_Level'] = df['Count'].apply(get_crowd_level)

    # --- Model Training ---
    X = df[['Day', 'Time']]
    y = df['Crowd_Level']
    
    categorical_features = ['Day', 'Time']
    one_hot = OneHotEncoder(handle_unknown='ignore')
    transformer = ColumnTransformer([("one_hot", one_hot, categorical_features)], remainder="passthrough")

    X_transformed = transformer.fit_transform(X)
    
    model = DecisionTreeClassifier()
    model.fit(X_transformed, y)
    
    print("AI 'Brain' is trained!")
    # Return the trained model and the transformer (for converting new data)
    return model, transformer

# --- 3. Website UI (Main Page) ---

st.title("👮 Welcome to the Intelligent Crowd Management System")
st.markdown("---") # Draws a horizontal line

# --- SECTION 1: AUTOMATIC FUTURE PREDICTION ---
st.header("🧠 Automatic Future Prediction")

# Load and train the AI model (or use the cached one)
model, transformer = train_prediction_model()

if model is None:
    st.warning("Prediction model is not trained yet. Please run the 'Live Counting' to save some data first.")
else:
    # --- This part runs automatically ---
    # Get the time 2 hours from now
    future_time = datetime.datetime.now() + datetime.timedelta(hours=2)
    future_day = future_time.strftime('%A')
    future_hour = future_time.hour
    future_time_of_day = get_time_of_day(future_hour)
    
    st.info(f"The AI is predicting the crowd for: **{future_day}, {future_time_of_day}** (2 hours from now)")
    
    # Prepare the data for the AI
    new_data = pd.DataFrame({'Day': [future_day], 'Time': [future_time_of_day]})
    new_data_transformed = transformer.transform(new_data)
    
    # Make the prediction
    prediction = model.predict(new_data_transformed)
    prediction_proba = model.predict_proba(new_data_transformed)
    
    # Display the prediction
    st.success(f"Prediction Result: The crowd level will be -> **{prediction[0]}**")
    
    # Display the confidence scores
    st.subheader("Prediction Confidence:")
    crowd_levels = model.classes_
    chances = prediction_proba[0]
    for level, chance in zip(crowd_levels, chances):
        st.write(f"  - **{level}**: {chance * 100:.2f}%")

# Draw a line to separate sections
st.markdown("\n---\n")

# --- SECTION 2: LIVE CROWD COUNTING ---
st.header("👁️ Live Crowd Counting & Alerts")

# Get the alert limit from the user with a slider
threshold = st.slider("Set Alert Threshold (Person Count):", min_value=1, max_value=50, value=5)

# 'Start'/'Stop' buttons
if 'stop' not in st.session_state:
    st.session_state.stop = True

start_button = st.button("Start Live Counting")
stop_button = st.button("Stop Counting")

if start_button:
    st.session_state.stop = False
if stop_button:
    st.session_state.stop = True
    st.info("Live feed stopped.")

# Placeholder for the video feed
frame_placeholder = st.empty()

# --- Live Video Logic ---
# This 'if' block runs only when 'Start' is clicked
if not st.session_state.stop:
    
    # ***BUG FIX 1:*** Load the YOLO model *inside* the 'if' block
    yolo_model = YOLO('yolov8n.pt')
    
    # Open the webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        st.error("Error: Could not open webcam. Please check permissions.")
    else:
        st.info("Webcam started! Press 'Stop Counting' to close.")
        
        # Settings for saving data
        SAVE_FILE = "crowd_log.csv"
        SAVE_INTERVAL = 10  # Save every 10 seconds
        last_save_time = time.time()
        
        # Check if the CSV file needs a header
        file_exists = os.path.isfile(SAVE_FILE)
        if not file_exists:
            with open(SAVE_FILE, mode='w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Timestamp', 'Count'])

        # Main loop: Read frames from the webcam
        while cap.isOpened() and not st.session_state.stop:
            success, frame = cap.read()
            if not success:
                st.error("Error: Could not read frame from camera.")
                break

            # Run YOLO detection
            results = yolo_model(frame, classes=0, verbose=False)
            person_count = len(results[0].boxes)
            
            # Draw boxes on the frame
            annotated_frame = results[0].plot()

            # Write the person count on the frame
            cv2.putText(annotated_frame, f'Person Count: {person_count}', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Check for RED ALERT
            if person_count >= threshold:
                cv2.putText(annotated_frame, "!!! RED ALERT !!!", (50, 450), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

            # Save data logic
            current_time = time.time()
            if current_time - last_save_time > SAVE_INTERVAL:
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                with open(SAVE_FILE, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([timestamp, person_count])
                print(f"Data saved: {timestamp}, {person_count}") # This prints to your terminal
                last_save_time = current_time
            
            # Convert frame color from BGR (OpenCV) to RGB (Streamlit)
            annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            
            # Display the frame on the website
            frame_placeholder.image(annotated_frame, channels="RGB")
        
        # ***BUG FIX 2:*** Release the camera *after* the loop stops, but *inside* the 'else' block
        cap.release()