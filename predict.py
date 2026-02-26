import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.compose import ColumnTransformer

# Step 1: Read the "Notebook" (Data)
try:
    data = pd.read_csv("data.csv")
    print("Step 1: Data file 'data.csv' has been read.")
except FileNotFoundError:
    print("Error: 'data.csv' file not found. Did you create the file?")
    exit()

# Step 2: Split the data into 'Questions' (X) and 'Answers' (y)
# The AI will learn to predict the 'y' column by looking at the 'X' columns
X = data[['day', 'Time', 'Event']] # 'Din' will be mapped to 'Day' if you used the English CSV
y = data['Crowd_Level']
print("Step 2: Data has been split into Questions (X) and Answers (y).")

# Step 3: Make the AI understand English (Categorical to Numerical)
# The AI doesn't understand 'Sunday' or 'Morning', it only understands 0s and 1s.
# 'OneHotEncoder' does exactly this job.
categorical_features = ['Din', 'Time', 'Event']
one_hot = OneHotEncoder()
transformer = ColumnTransformer([("one_hot",
                                  one_hot,
                                  categorical_features)],
                                  remainder="passthrough")

X_transformed = transformer.fit_transform(X)
print("Step 3: Converted English (text) to Maths (0,1) for the AI.")


# Step 4: Teach the AI (Train the Model)
# We are using a 'brain' (model) called DecisionTreeClassifier
model = DecisionTreeClassifier()
model.fit(X_transformed, y) # Here the AI is learning from the data
print("Step 4: The AI has read all the data and has learned! (Training done)!")

# -----------------------------------------------------------------
# Now the AI is Ready! Let's ask it questions
# -----------------------------------------------------------------
print("\n--- AI Prediction System is Ready ---")

# New Question:
# We will ask what happens on 'Sunday', 'Evening', when there is an 'Event' ('Yes')
new_data = pd.DataFrame({
    'Din': ['Sunday'],
    'Time': ['Evening'],
    'Event': ['Yes']
})

# The question must also be converted to Maths (0,1)
new_data_transformed = transformer.transform(new_data)

# Ask the AI for an answer (Prediction)
prediction = model.predict(new_data_transformed)

print(f"Your Question: Day=Sunday, Time=Evening, Event=Yes")
print(f"AI's Prediction: Crowd Level will be -> {prediction[0]}")


# One more Question:
# We will ask what happens on 'Tuesday', 'Morning', when there is 'No' Event
new_data_2 = pd.DataFrame({
    'D': ['Tuesday'],
    'Time': ['Morning'],
    'Event': ['No']
})
new_data_2_transformed = transformer.transform(new_data_2)
prediction_2 = model.predict(new_data_2_transformed)

print(f"\nYour Question: Day=Tuesday, Time=Morning, Event=No")
print(f"AI's Prediction: Crowd Level will be -> {prediction_2[0]}")