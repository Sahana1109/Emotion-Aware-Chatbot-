import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import os


def load_training_dataset():
    """Load the user-provided emotion dataset from train.txt.

    Expected line format:
    text;emotion
    """
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    default_dataset_path = os.path.abspath(os.path.join(project_root, "..", "train.txt"))

    if not os.path.exists(default_dataset_path):
        raise FileNotFoundError(
            f"Dataset not found at {default_dataset_path}. "
            "Place train.txt in the workspace root."
        )

    # The dataset uses ';' as separator and has no header row.
    data = pd.read_csv(
        default_dataset_path,
        sep=";",
        header=None,
        names=["text", "emotion"],
        encoding="utf-8",
    )

    # Basic cleanup for safe training.
    data = data.dropna(subset=["text", "emotion"])
    data["text"] = data["text"].astype(str).str.strip()
    data["emotion"] = data["emotion"].astype(str).str.strip().str.lower()
    data = data[(data["text"] != "") & (data["emotion"] != "")]

    return data


def train_emotion_model():
    # Load real dataset from train.txt
    data = load_training_dataset()
    print(f"Loaded dataset rows: {len(data)}")
    print("Emotion distribution:")
    print(data["emotion"].value_counts())

    # Vectorize text
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(data["text"])
    y = data["emotion"]

    # Split data for training and testing
    # Try stratified split first so all emotions are represented in train/test.
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    except ValueError:
        # Fallback if any class has too few samples for stratification.
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

    # Train models on resampled data
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "SVM": SVC(class_weight="balanced"),
        "Random Forest": RandomForestClassifier(random_state=42, class_weight="balanced"),
    }

    best_model = None
    best_score = 0

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\n{name} Accuracy: {accuracy:.4f}")
        print(f"{name} Classification Report:\n", classification_report(y_test, y_pred, zero_division=0))
        print(f"{name} Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

        score = accuracy
        if score > best_score:
            best_score = score
            best_model = model

    # Save the best model
    models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../models'))
    os.makedirs(models_dir, exist_ok=True)

    with open(os.path.join(models_dir, "emotion_model.pkl"), "wb") as f:
        pickle.dump(best_model, f)

    # Save the vectorizer
    with open(os.path.join(models_dir, "vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)

    print(f"\nBest model saved with accuracy: {best_score:.4f}")

if __name__ == "__main__":
    train_emotion_model()