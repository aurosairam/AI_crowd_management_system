import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.compose import ColumnTransformer
import datetime

# --- Part A: Cleaning and Preparing the Data ---

print("Step 1: Reading your new 'crowd_log.csv' data...")
# First, check if the file exists
try:
    df = pd.read_csv("crowd_log.csv")
    if df.empty:
        print("Error: 'crowd_log.csv' file is empty.")
        print("Please run 'count_and_save.py' for a while to save some data first.")
        exit()
except FileNotFoundError:
    print("Error: 'crowd_log.csv' file not found.")
    print("Please run 'count_and_save.py' first.")
    exit()


print("Step 2: Converting Time into Day, Morning/Evening...")

# Convert 'Timestamp' column to 'datetime' object (so the computer can understand time)
df['Timestamp'] = pd.to_datetime(df['Timestamp'])

# Extract 'Day' (Monday, Sunday) from the time
df['Day'] = df['Timestamp'].dt.day_name() # Changed 'Din' to 'Day'

# Extract 'Hour' from the time
df['Hour'] = df['Timestamp'].dt.hour # Changed 'Ghanta' to 'Hour'

# Function to convert the hour into Morning, Afternoon, Evening
def get_time_of_day(hour):
    if 5 <= hour < 12:
        return 'Morning'
    elif 12 <= hour < 17:
        return 'Afternoon'
    elif 17 <= hour < 21:
        return 'Evening'
    else:
        return 'Night'

# Apply the above function to the 'Hour' column
df['Time'] = df['Hour'].apply(get_time_of_day)

# Function to convert 'Count' into 'Crowd_Level'
def get_crowd_level(count):
    if count < 5:
        return 'Low'
    elif 5 <= count < 20:
        return 'Medium'
    else:
        return 'High'

# Apply the above function to the 'Count' column
df['Crowd_Level'] = df['Count'].apply(get_crowd_level)

print("Data is ready! Here's how it looks:")
# Show only the necessary columns
print(df[['Day', 'Time', 'Crowd_Level']].head()) # Changed 'Din' to 'Day'


# --- Part B: Training the AI on the New Data ---

print("\nStep 3: Training the AI on the new data...")

# Question (X) = Day and Time
X = df[['Day', 'Time']] # Changed 'Din' to 'Day'
# Answer (y) = Crowd Level
y = df['Crowd_Level']

# Making the AI understand English as Maths (0,1)
categorical_features = ['Day', 'Time'] # Changed 'Din' to 'Day'
one_hot = OneHotEncoder(handle_unknown='ignore') # handle_unknown='ignore' is important
transformer = ColumnTransformer([("one_hot",
                                  one_hot,
                                  categorical_features)],
                                  remainder="passthrough")

X_transformed = transformer.fit_transform(X)

# Creating and training the AI 'Brain' (Model)
model = DecisionTreeClassifier()
model.fit(X_transformed, y)

print("Step 4: The AI has been trained on your NEW data!")

# --- Part C: Asking the New AI a Question (about the Future) ---
print("\n--- AI Prediction System (Future) ---")

# Find out the time 2 hours from now
future_time = datetime.datetime.now() + datetime.timedelta(hours=2)

# Extract 'Day' and 'Time' from that future time
future_day = future_time.strftime('%A') # e.g., 'Friday'
future_hour = future_time.hour          # e.g., 14 (2 PM)

# Convert the hour into Morning/Evening/etc.
# (This function is defined again, which is okay, but you could define it just once at the top)
def get_time_of_day(hour):
    if 5 <= hour < 12: return 'Morning'
    elif 12 <= hour < 17: return 'Afternoon'
    elif 17 <= hour < 21: return 'Evening'
    else: return 'Night'

future_time_of_day = get_time_of_day(future_hour)

print(f"In 2 hours, it will be: Day={future_day}, Time={future_time_of_day}")

# Prepare data to ask the AI
new_data = pd.DataFrame({
    'Day': [future_day], # Changed 'Din' to 'Day'
    'Time': [future_time_of_day]
})

# Convert the question into Maths
new_data_transformed = transformer.transform(new_data)

# Ask the AI for an answer
prediction = model.predict(new_data_transformed)
prediction_proba = model.predict_proba(new_data_transformed) # Find out the probability/chance

# Also see the probability for each crowd level
crowd_levels = model.classes_
chances = prediction_proba[0]

print(f"\nAI's Prediction: Crowd Level will be -> {prediction[0]}")
print("Prediction Probability (Confidence):")
for level, chance in zip(crowd_levels, chances):
    print(f"  - {level}: {chance * 100:.2f}%")