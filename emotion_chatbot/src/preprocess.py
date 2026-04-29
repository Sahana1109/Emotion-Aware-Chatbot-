import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import string


_NLP_RESOURCES_READY = False
_LEMMATIZER = WordNetLemmatizer()
_STOP_WORDS = None


def _ensure_nltk_resources():
    global _NLP_RESOURCES_READY
    if _NLP_RESOURCES_READY:
        return

    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', quiet=True)

    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet', quiet=True)

    _NLP_RESOURCES_READY = True


def _get_stop_words():
    global _STOP_WORDS
    if _STOP_WORDS is None:
        _STOP_WORDS = set(stopwords.words('english'))
    return _STOP_WORDS

def preprocess_text(text):
    _ensure_nltk_resources()
    stop_words = _get_stop_words()

    # Lowercase
    text = text.lower()

    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Tokenize and remove stopwords
    words = [word for word in text.split() if word not in stop_words]

    # Lemmatize
    words = [_LEMMATIZER.lemmatize(word) for word in words]

    return ' '.join(words)