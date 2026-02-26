import cv2
from ultralytics import YOLO
import csv
import datetime
import time
import os

# Load the model (it will download from the internet in 1-2 minutes)
# 'yolov8n.pt' is a small and fast model
print("Model loading... Please wait...")
model = YOLO('yolov8n.pt')

# --- Save Settings ---
SAVE_FILE = "crowd_log.csv"      # Data will be saved in this file
SAVE_INTERVAL = 10               # Will save the count every 10 seconds
CROWD_THRESHOLD = 5              # <-- This is the alert limit for the person count

# Check if the file already exists
file_exists = os.path.isfile(SAVE_FILE)

# If the file doesn't exist, write the header (column names)
if not file_exists:
    # Note: Fixed potential IndentationError here by removing hidden spaces
    with open(SAVE_FILE, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Timestamp', 'Count'])
    print(f"New log file created: {SAVE_FILE}")
# --- Settings End ---
print("Model loaded successfully!")


# Start your laptop's webcam (0 = default webcam)
cap = cv2.VideoCapture(0)
# Start the timer for saving
last_save_time = time.time()
print("Starting webcam...")

if not cap.isOpened():
    print("Error: Could not start webcam. Please check.")
else:
    print("Webcam started! Press 'q' to quit.")

    # This loop will run as long as the webcam is on
    while True:
        # Read a photo (frame) from the camera
        success, frame = cap.read()
        
        if not success:
            print("Error: Could not read frame from camera.")
            break

        # The Real Magic: Tell the YOLO model to find 'person' in this frame
        # classes=0 means "only find the 'person' class (class ID 0)"
        # verbose=False means "don't show unnecessary text"
        results = model(frame, classes=0, verbose=False) 
        
        # All detected people will be in 'results[0].boxes'
        
        # Count how many people were found
        person_count = len(results[0].boxes)
        
        # --- Data Saving Logic ---
        current_time = time.time()
        
        # Check if 10 seconds have passed
        if current_time - last_save_time > SAVE_INTERVAL:
            
            # Get the current time in a good format
            # e.g., "2025-10-22 11:30:05"
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            # Print in the terminal that we are saving
            print(f"Saving data... Time: {timestamp}, Count: {person_count}")
            
            # Open the file in 'a' (append) mode (so old data is not deleted)
            with open(SAVE_FILE, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([timestamp, person_count])
                
            # Reset the time for the next save
            last_save_time = current_time
        # --- Logic End ---

        # -----------------------------------------------
        # Now let's show the Count and Box on the screen
        # -----------------------------------------------
        
        # 1. Draw boxes on the detected people
        annotated_frame = results[0].plot()

        # 2. Write 'Person Count' on the screen
        cv2.putText(
            annotated_frame, 
            f'Person Count: {person_count}', 
            (10, 40),                     # Where to write it (a little below the corner)
            cv2.FONT_HERSHEY_SIMPLEX,     # Font style
            1.2,                          # Font size (a bit larger)
            (0, 0, 255),                  # Font color (Red)
            3                             # Font thickness (a bit thicker)
        )
        
        # --- ADD NEW CODE FROM HERE ---
        # Check if the count is greater than or equal to the threshold
        if person_count >= CROWD_THRESHOLD:
            # If it's greater, show a RED WARNING
            cv2.putText(
                annotated_frame, 
                "!!! RED ALERT: CROWD IS TOO LARGE !!!", 
                (50, 450),                    # At the bottom of the screen
                cv2.FONT_HERSHEY_SIMPLEX,     
                1.0,                          # Size
                (0, 0, 255),                  # Color (Pure Red)
                3                             # Thickness
            )
        # --- NEW CODE ENDS HERE ---

        # Show the frame in a window
        cv2.imshow("My AI Crowd System", annotated_frame)

        # If the user presses the 'q' key, stop the program
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Program stopped by user.")
            break

# Close and release everything cleanly
cap.release()
cv2.destroyAllWindows()