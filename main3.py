import streamlit as st
import pandas as pd
import numpy as np
import os
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from fuzzywuzzy import fuzz
from joblib import dump, load

# Load data
@st.cache_data
def load_data():
    Countries = pd.read_csv(r'C:\Users\SaiKr\OneDrive\Documents\Desktop\Trailmod\Countries.csv', header=None, names=['place'])
    ISO3 = pd.read_csv(r'C:\Users\SaiKr\OneDrive\Documents\Desktop\Trailmod\ISO3.csv', header=None, names=['place'])
    IndianCities = pd.read_csv(r'C:\Users\SaiKr\OneDrive\Documents\Desktop\Trailmod\IndianCities.csv', header=None, names=['place'])
    WorldCities = pd.read_csv(r'C:\Users\SaiKr\OneDrive\Documents\Desktop\Trailmod\Worldcts.csv', header=None, names=['place'])
    dictionary = pd.read_csv(r'C:\Users\SaiKr\OneDrive\Documents\Desktop\Trailmod\DictioinaryWords.csv', header=None, names=['word'])

    # Combine all place names into a single list and ensure all are strings, removing duplicates
    places = pd.concat([Countries, ISO3, IndianCities, WorldCities], ignore_index=True)['place'].astype(str).drop_duplicates().unique()

    # Load ignore words
    ignore_words = set(dictionary['word'].astype(str).str.lower())

    return places, ignore_words

# Preprocess dataset
@st.cache_data
def create_dataset(places, num_samples=6000):
    data = []
    for place in places:
        data.append((place.lower(), 1))  # Convert to lowercase
    non_places = ["this", "is", "a", "sample", "text", "with", "no", "place", "names", "book", "hello", "computer", "apple"]
    for _ in range(num_samples):
        text = ' '.join(np.random.choice(non_places, size=np.random.randint(5, 15)))
        data.append((text, 0))  # 0 indicates it's not a place name
    return pd.DataFrame(data, columns=["text", "label"])

# Train and save models
def train_and_save_models():
    df = create_dataset(places)
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(df["text"].astype(str))
    y = df["label"]

    # Split data into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train models
    rf_model = RandomForestClassifier(n_estimators=20, random_state=42)
    svm_model = SVC(kernel='linear', probability=True, random_state=42)
    log_reg_model = LogisticRegression(max_iter=300, random_state=42)

    # Create ensemble model
    ensemble_model = VotingClassifier(estimators=[
        ('rf', rf_model),
        ('svm', svm_model),
        ('lr', log_reg_model)], voting='soft')

    # Fit ensemble model
    ensemble_model.fit(X_train, y_train)

    # Save the model and vectorizer
    dump(ensemble_model, 'ensemble_model.joblib')
    dump(vectorizer, 'vectorizer.joblib')

    return ensemble_model, vectorizer, X_test, y_test

# Load pre-trained models or train them if they don't exist
def load_or_train_models():
    if not os.path.exists('ensemble_model.joblib') or not os.path.exists('vectorizer.joblib'):
        return train_and_save_models()
    else:
        return load_models()

# Load models
@st.cache_resource
def load_models():
    ensemble_model = load('ensemble_model.joblib')
    vectorizer = load('vectorizer.joblib')
    X_test = None  # You may want to handle test data separately
    y_test = None  # You may want to handle test data separately
    return ensemble_model, vectorizer, X_test, y_test

# Function to identify place names in a user-provided sentence with fuzzy matching
def identify_places(sentence, vectorizer, model, places, ignore_words):
    words = sentence.split()
    identified_places = []
    for word in words:
        word_lower = word.lower()  # Convert word to lowercase
        if word_lower in ignore_words:
            continue  # Skip this word if it's in the ignore list
        word_vector = vectorizer.transform([word_lower])
        prediction = model.predict(word_vector)
        if prediction == 1:
            if word_lower in places and word_lower not in ignore_words:
                identified_places.append(word_lower)
            else:
                best_match = None
                highest_ratio = 0
                for place in places:
                    if place.lower() in ignore_words:
                        continue  # Skip the place if it's in the ignore list
                    ratio = fuzz.ratio(word_lower, place.lower())
                    if ratio > highest_ratio:
                        highest_ratio = ratio
                        best_match = place
                if highest_ratio > 80:
                    identified_places.append(best_match)
    return identified_places

# Main Streamlit app
st.title("Place Name Identifier")

# Load data and models
places, ignore_words = load_data()
ensemble_model, vectorizer, X_test, y_test = load_or_train_models()

# Evaluate model and display accuracy
if X_test is not None and y_test is not None:
    y_pred = ensemble_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    st.write(f"Model Accuracy: {accuracy * 100:.2f}%")

# Input from user
user_input = st.text_area("Enter your sentence:")

if st.button("Identify Places"):
    if user_input:
        identified_places = identify_places(user_input, vectorizer, ensemble_model, places, ignore_words)
        st.subheader("Identified Places:")
        st.write(', '.join(identified_places))
    else:
        st.write("Please enter a sentence.")
