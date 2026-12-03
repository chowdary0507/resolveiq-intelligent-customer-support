

import streamlit as st
import joblib
import re
import sys
from pathlib import Path

# Add the main project folder to Python's search path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.business_routing import get_routing_details, get_priority


# Load the trained model and vectorizer
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
model = joblib.load("models/linear_svm.pkl")

# Page configuration
st.set_page_config(
    page_title="Customer Support Ticket Classifier",
    page_icon="🎫"
)

st.title("Intelligent Customer Support Ticket Routing")
st.write("Enter a customer message to classify and route the support ticket.")

# Customer message input
message = st.text_area("Enter customer message:")

if st.button("Classify Ticket"):

    if message.strip():

        # Clean the customer message
        cleaned_text = message.lower()
        cleaned_text = re.sub(r"\{\{.*?\}\}", " placeholder ", cleaned_text)
        cleaned_text = re.sub(r"\s+", " ", cleaned_text).strip()

        # Convert text into TF-IDF features
        message_vector = vectorizer.transform([cleaned_text])

        # Predict customer intent
        predicted_intent = model.predict(message_vector)[0]

        # Get business routing details
        category, department = get_routing_details(predicted_intent)
        priority = get_priority(predicted_intent)

        # Display results
        st.subheader("Ticket Classification Results")

        st.write("**Predicted Intent:**", predicted_intent)
        st.write("**Category:**", category)
        st.write("**Department:**", department)
        st.write("**Suggested Priority:**", priority)

    else:
        st.warning("Please enter a customer message.")
