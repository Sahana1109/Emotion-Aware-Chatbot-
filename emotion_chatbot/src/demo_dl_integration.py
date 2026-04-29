import argparse

from preprocess import preprocess_text
from response_generator import generate_response
from emotion_classifier import predict_emotion
from dl_emotion_classifier import predict_emotion_dl


def predict_with_backend(text, backend):
    mode = (backend or "auto").strip().lower()
    if mode == "ml":
        return predict_emotion(text), "ml", None

    if mode == "dl":
        label, score = predict_emotion_dl(text)
        return label, "dl", score

    # auto mode: try DL, fallback to ML
    try:
        label, score = predict_emotion_dl(text)
        return label, "dl", score
    except Exception:
        return predict_emotion(text), "ml", None


def main():
    parser = argparse.ArgumentParser(
        description="Demo ML + DL integrated emotion pipeline"
    )
    parser.add_argument(
        "--text",
        default="I feel very lonely and stressed today.",
        help="Input text to process",
    )
    parser.add_argument(
        "--backend",
        choices=["ml", "dl", "auto"],
        default="auto",
        help="Emotion backend",
    )
    args = parser.parse_args()

    emotion, backend_used, score = predict_with_backend(args.text, args.backend)
    response = generate_response(preprocess_text(args.text))

    print("Input:", args.text)
    print("Emotion:", emotion)
    print("Emotion backend used:", backend_used)
    if score is not None:
        print("Emotion confidence:", score)
    print("Response:", response)


if __name__ == "__main__":
    main()
