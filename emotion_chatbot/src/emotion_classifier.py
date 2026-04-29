import pickle
import os


_EMOTION_MODEL = None
_VECTORIZER = None


def load_emotion_model():
    global _EMOTION_MODEL, _VECTORIZER
    if _EMOTION_MODEL is not None and _VECTORIZER is not None:
        return _EMOTION_MODEL, _VECTORIZER

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    model_path = os.path.join(base_dir, "models", "emotion_model.pkl")
    vectorizer_path = os.path.join(base_dir, "models", "vectorizer.pkl")

    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        raise FileNotFoundError("Model or vectorizer file not found. Please train the model first.")

    with open(model_path, 'rb') as f:
        _EMOTION_MODEL = pickle.load(f)

    with open(vectorizer_path, 'rb') as f:
        _VECTORIZER = pickle.load(f)

    return _EMOTION_MODEL, _VECTORIZER

def predict_emotion(text):
    model, vectorizer = load_emotion_model()
    text_vectorized = vectorizer.transform([text])
    prediction = model.predict(text_vectorized)
    return prediction[0]