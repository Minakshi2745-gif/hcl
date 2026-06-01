import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt
from lime.lime_text import LimeTextExplainer

# Page configuration
st.set_page_config(
    page_title="Complaint Classifier",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS Styling
st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

h1 {
    color: #FFFFFF;
    text-align: center;
    font-size: 48px;
}

h2, h3 {
    color: #FFFFFF;
}

.stTextArea textarea {
    background-color: #262730;
    color: white;
    border-radius: 10px;
    font-size: 18px;
}

.stButton button {
    background: linear-gradient(to right, #4facfe, #00f2fe);
    color: white;
    border: none;
    border-radius: 10px;
    height: 50px;
    width: 220px;
    font-size: 18px;
    font-weight: bold;
}

.result-box {
    background-color: #1f6f43;
    padding: 20px;
    border-radius: 12px;
    font-size: 24px;
    color: white;
    text-align: center;
    margin-top: 20px;
}

.info-box {
    background-color: #262730;
    padding: 15px;
    border-radius: 10px;
    color: white;
    margin-bottom: 15px;
}

</style>
""", unsafe_allow_html=True)

# Load model and vectorizer
model = pickle.load(open("models/complaint_model.pkl", "rb"))
vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))

#Dataset data
category_counts = {
    "credit_reporting": 91200,
    "debt_collection": 22800,
    "mortgages_and_loans": 19500,
    "credit_card": 16300,
    "retail_banking": 12600
}

# LIME explainer
class_names = list(category_counts.keys())

explainer = LimeTextExplainer(class_names=class_names)

# Title
st.title("🤖 Customer Complaint Classification and Resolution Insights")

st.markdown("""
<div class="info-box">
This system classifies customer complaints into different financial categories using NLP and Machine Learning.
</div>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("📌 Project Information")

st.sidebar.info("""
### Features
- NLP Complaint Classification
- TF-IDF Vectorization
- Machine Learning Prediction
- Complaint Trend Insights
- Streamlit Dashboard
""")

st.sidebar.success("Model Accuracy: 87.1%")

# Layout columns
col1, col2 = st.columns([2, 1])

with col1:

    st.subheader("📝 Enter Customer Complaint")

    user_input = st.text_area(
        "Complaint Text",
        height=200,
        placeholder="Type customer complaint here..."
    )

    if st.button("🔍Predict Complaint Category"):

        if user_input.strip() != "":

            transformed_text = vectorizer.transform([user_input])

            prediction = model.predict(transformed_text)

            st.markdown(
                f"""
                <div class="result-box">
                Predicted Category:<br><br>
                <b>{prediction[0]}</b>
                </div>
                """,
                unsafe_allow_html=True
            )
                        # Prediction probabilities
            probabilities = model.predict_proba(transformed_text)[0]

            # LIME explanation
            def predict_proba(texts):
                transformed = vectorizer.transform(texts)
                return model.predict_proba(transformed)

            explanation = explainer.explain_instance(
                user_input,
                predict_proba,
                num_features=6
            )

            # Confidence score
            confidence = max(probabilities) * 100

            st.subheader("🧠 AI Prediction Explanation")

            st.markdown(
                f"""
                <div style="
                    background-color:#262730;
                    padding:15px;
                    border-radius:10px;
                    color:white;
                    font-size:20px;
                    margin-bottom:20px;
                ">
                🎯 <b>Prediction Confidence:</b> {confidence:.2f}%
                </div>
                """,
                unsafe_allow_html=True
            )

            # Convert explanation to list
            explanation_list = explanation.as_list()

            st.write("### Important Words Influencing Prediction")

            # Show explanation cards
            for word, score in explanation_list:

                if score > 0:
                    color = "#1f9d55"
                    effect = "⬆ Strong Positive Impact"

                else:
                    color = "#d64545"
                    effect = "⬇ Negative Impact"

                st.markdown(
                    f"""
                    <div style="
                        background-color:{color};
                        padding:8px;
                        border-radius:8px;
                        color:white;
                        margin-bottom:8px;
                        font-size:15px;
                    ">
                    <b>{word}</b><br>
                    Impact Score: {score:.3f}<br>
                    {effect}
                    </div>
                    """,
                    unsafe_allow_html=True
                )


        else:
            st.warning("Please enter complaint text.")

with col2:

    st.subheader("📊 Dataset Overview")

    st.metric("Total Complaints", sum(category_counts.values()))
    st.metric("Categories", len(category_counts))

    top_category = max(category_counts, key=category_counts.get)

    st.metric("Top Category", top_category)

    # Complaint Insights Section
    st.subheader("📊 Complaint Insights")\

    category_counts = pd.Series(category_counts)
        # LEFT SIDE → BAR GRAPH

    fig_bar, ax_bar = plt.subplots(figsize=(8, 5))

    category_counts.plot(
        kind='bar',
        ax=ax_bar
    )

    ax_bar.tick_params(axis='x', labelsize=8, rotation=10)
    ax_bar.tick_params(axis='y', labelsize=8)

    plt.title("Complaint Category Trends", fontsize=11)

    st.pyplot(fig_bar)

    
# PIE CHART
    fig2, ax2 = plt.subplots(figsize=(8, 5))

    category_counts.plot(
        kind='pie',
        autopct='%1.0f%%',
        ax=ax2,
        textprops={'fontsize': 8}
    )

    plt.ylabel("")

    st.pyplot(fig2)


# Footer
st.markdown("---")

st.markdown(
    "<center>Developed using Machine Learning, NLP, TF-IDF & Streamlit</center>",
    unsafe_allow_html=True
)
