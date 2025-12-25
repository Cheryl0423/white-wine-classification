# Student ID: 12890071
# Name: Cheryl 李祐萱

import streamlit as st 
import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, f1_score

st.title("White Wine Quality Classification App") # Set the app title

@st.cache_data # Use cache to speed up data loading
def load_data(): # Define data loading function
    return pd.read_csv("winequality-white.csv", sep=";") # Read CSV with semicolon

df = load_data() # Execute data loading

st.sidebar.header("Model Settings") # Create sidebar header
model_name = st.sidebar.selectbox("Select Classifier", ("Random Forest", "SVM", "Decision Tree")) # Model selection [cite: 23]

X = df.iloc[:, 0:11] # Select first 11 columns as features [cite: 19]
y = df.iloc[:, 11] # Select 12th column as target [cite: 19]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) # Split data

def get_classifier(name): # Define function to get model
    if name == "Random Forest": # If Random Forest selected
        return RandomForestClassifier(n_estimators=100) # Return RF model
    elif name == "SVM": # If SVM selected
        return SVC() # Return SVM model
    else: # If Decision Tree selected
        return DecisionTreeClassifier() # Return DT model

clf = get_classifier(model_name) # Initialize the classifier
clf.fit(X_train, y_train) # Train the model with training data
y_pred = clf.predict(X_test) # Predict the testing data

st.subheader(f"Model Results: {model_name}") # Show subheader with model name

acc = accuracy_score(y_test, y_pred) # Calculate Accuracy [cite: 9]
prec = precision_score(y_test, y_pred, average='weighted', zero_division=0) # Calculate Precision [cite: 9]
f1 = f1_score(y_test, y_pred, average='weighted') # Calculate F1 Score [cite: 9]

results = {'Metric': ['Accuracy', 'Precision', 'F1 Score'], 'Value': [f"{acc:.4f}", f"{prec:.4f}", f"{f1:.4f}"]} # Store results
st.table(pd.DataFrame(results)) # Display results in a table [cite: 24]

if st.checkbox("Show Raw Dataset"): # Add checkbox to show data [cite: 24]
    st.write(df) # Display the dataframe