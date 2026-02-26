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

# --- Part C: Asking the New AI a Question ---
print("\n--- AI Prediction System (New Data) ---")

# Ask a question:
# NOTE: Only enter a Day/Time that is in your data
# e.g., if you only recorded data for 'Wednesday' and 'Morning',
# then ask for that.
new_data = pd.DataFrame({
    'Day': ['Wednesday'], # Change this according to your data
    'Time': ['Morning']   # Change this too
})

# Convert the question into Maths
new_data_transformed = transformer.transform(new_data)

# Ask the AI for an answer
prediction = model.predict(new_data_transformed)

print(f"Your Question: Day={new_data['Day'][0]}, Time={new_data['Time'][0]}")
print(f"AI's Prediction: Crowd Level will be -> {prediction[0]}")