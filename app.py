import gradio as gr
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download NLTK resources
nltk.download('stopwords')
nltk.download('punkt')

# Load artifacts
vectorizer = joblib.load("tfidf_vectorizer.joblib")
model = joblib.load("svc_model.joblib")

def preprocess_text(text):
    # Replicate notebook's data processing
    text = text.lower()
    text = re.sub(r'<br />', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    tokens = word_tokenize(text)
    filtered = [word for word in tokens if word not in stopwords.words('english')]
    return ' '.join(filtered)

def predict_sentiment(review):
    processed = preprocess_text(review)
    features = vectorizer.transform([processed])
    prediction = model.predict(features)[0]
    return "Positive 😊" if prediction == 1 else "Negative 😠"

# Gradio interface
interface = gr.Interface(
    fn=predict_sentiment,
    inputs=gr.Textbox(label="Enter Movie Review", placeholder="This movie was..."),
    outputs=gr.Textbox(label="Prediction"),
    title="IMDB Review Sentiment Analyzer",
    description="Predicts if a movie review is positive or negative using machine learning"
)

interface.launch()