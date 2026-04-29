import os

_DL_PIPELINE = None


def _path_is_usable(path_value):
    if not path_value:
        return False

    # On Windows, reject paths pointing to missing drives (for example E:\).
    drive, _ = os.path.splitdrive(path_value)
    if drive and not os.path.exists(f"{drive}{os.sep}"):
        return False

    return True


def _ensure_hf_cache_paths():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    hf_home = os.path.join(base_dir, ".cache", "huggingface")
    hub_cache = os.path.join(hf_home, "hub")
    transformers_cache = os.path.join(hf_home, "transformers")

    os.makedirs(hf_home, exist_ok=True)
    os.makedirs(hub_cache, exist_ok=True)
    os.makedirs(transformers_cache, exist_ok=True)

    current_hf_home = os.environ.get("HF_HOME")
    current_hub_cache = os.environ.get("HUGGINGFACE_HUB_CACHE")
    current_transformers_cache = os.environ.get("TRANSFORMERS_CACHE")

    if not _path_is_usable(current_hf_home):
        os.environ["HF_HOME"] = hf_home
    if not _path_is_usable(current_hub_cache):
        os.environ["HUGGINGFACE_HUB_CACHE"] = hub_cache
    if not _path_is_usable(current_transformers_cache):
        os.environ["TRANSFORMERS_CACHE"] = transformers_cache


def _normalize_label(raw_label):
    label = str(raw_label or "").strip().lower()

    mapping = {
        "happiness": "joy",
        "happy": "joy",
        "joy": "joy",
        "anger": "anger",
        "angry": "anger",
        "sad": "sadness",
        "sadness": "sadness",
        "fear": "fear",
        "surprise": "surprise",
        "love": "love",
    }
    return mapping.get(label, label)


def dl_backend_available():
    try:
        from transformers import pipeline  # noqa: F401

        return True
    except Exception:
        return False


def dl_model_is_loaded():
    return _DL_PIPELINE is not None


def _get_model_name():
    return os.environ.get(
        "EMOTION_DL_MODEL",
        "j-hartmann/emotion-english-distilroberta-base",
    )


def _load_pipeline():
    global _DL_PIPELINE
    if _DL_PIPELINE is not None:
        return _DL_PIPELINE

    _ensure_hf_cache_paths()

    try:
        from transformers import pipeline
    except Exception as exc:
        raise RuntimeError(
            "Transformers pipeline is unavailable. Install transformers and torch."
        ) from exc

    _DL_PIPELINE = pipeline(
        "text-classification",
        model=_get_model_name(),
        top_k=None,
    )
    return _DL_PIPELINE


def predict_emotion_dl(text):
    if text is None or not str(text).strip():
        raise ValueError("Text is required for DL emotion prediction.")

    classifier = _load_pipeline()
    raw_scores = classifier(str(text), truncation=True)

    # Pipeline returns a nested list for a single input.
    if not isinstance(raw_scores, list) or not raw_scores:
        raise RuntimeError("DL classifier returned no scores.")

    candidate_scores = raw_scores[0] if isinstance(raw_scores[0], list) else raw_scores
    if not candidate_scores or not isinstance(candidate_scores, list):
        raise RuntimeError("DL classifier returned empty label scores.")

    scored_items = [item for item in candidate_scores if isinstance(item, dict)]
    if not scored_items:
        raise RuntimeError("DL classifier returned invalid score objects.")

    best = max(scored_items, key=lambda item: float(item.get("score", 0.0)))
    label = _normalize_label(best.get("label", "unknown"))
    score = round(float(best.get("score", 0.0)), 4)
    return label, score
