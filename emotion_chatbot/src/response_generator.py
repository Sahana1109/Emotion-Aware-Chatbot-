import pandas as pd
import os
import json
import urllib.request
import urllib.error
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Optional LLM support via either:
# - Ollama (recommended for local Mistral on Windows)
# - Hugging Face transformers
_LLM_PIPELINE = None

# Provider selection:
# - auto (default): prefer ollama if available, else HF
# - ollama: call local Ollama HTTP API
# - hf: use Hugging Face transformers
_LLM_PROVIDER = os.environ.get(
    "RESPONSE_LLM_PROVIDER",
    os.environ.get("EMOTION_RESPONSE_LLM_PROVIDER", "auto"),
).strip().lower()

# Model selection:
# - For `ollama`: default is "mistral" (what `ollama run mistral` uses)
# - For `hf`: default is a Mistral Instruct model id.
_LLM_MODEL_NAME = os.environ.get(
    "RESPONSE_LL_MODEL",
    os.environ.get("EMOTION_RESPONSE_LL_MODEL", "mistralai/Mistral-7B-Instruct-v0.3"),
)
_OLLAMA_MODEL = os.environ.get(
    "RESPONSE_OLLAMA_MODEL",
    os.environ.get("EMOTION_RESPONSE_OLLAMA_MODEL", "llama3.2:3b"),
)
_OLLAMA_URL = os.environ.get(
    "RESPONSE_OLLAMA_URL",
    os.environ.get("EMOTION_RESPONSE_OLLAMA_URL", "http://127.0.0.1:11434"),
).rstrip("/")

# Keep last LLM load error so callers can diagnose missing deps / gated model access.
_LLM_LAST_ERROR = None


def _load_llm_pipeline():
    global _LLM_PIPELINE
    if _LLM_PIPELINE is not None:
        return _LLM_PIPELINE

    global _LLM_LAST_ERROR
    _LLM_LAST_ERROR = None

    try:
        # Import lazily because transformers is optional and large.
        from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
        import torch

        model_name = _LLM_MODEL_NAME
        use_cuda = torch.cuda.is_available()

        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if use_cuda else torch.float32,
            low_cpu_mem_usage=True,
            device_map="auto" if use_cuda else None,
        )

        # Pipeline will run on CPU if device=-1. If CUDA is available, device=0.
        device = 0 if use_cuda else -1
        _LLM_PIPELINE = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            device=device,
        )
        return _LLM_PIPELINE
    except Exception as exc:
        # If loading the LLM fails (missing package, no model, OOM), return None.
        _LLM_LAST_ERROR = exc
        _LLM_PIPELINE = None
        return None


def _ollama_post(path, payload, timeout_seconds=30):
    url = f"{_OLLAMA_URL}{path}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw)


def _ollama_get(path, timeout_seconds=2):
    url = f"{_OLLAMA_URL}{path}"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw)


def _ollama_available():
    try:
        _ollama_get("/api/tags", timeout_seconds=1.5)
        return True
    except Exception:
        return False


def _ollama_tags():
    """Return Ollama tags payload (list of models) or raise."""
    return _ollama_get("/api/tags", timeout_seconds=2.5)


def _ollama_list_model_names():
    try:
        tags = _ollama_tags()
        models = tags.get("models") if isinstance(tags, dict) else None
        if not isinstance(models, list):
            return []
        names = []
        for item in models:
            name = item.get("name") if isinstance(item, dict) else None
            if isinstance(name, str) and name.strip():
                names.append(name.strip())
        return names
    except Exception:
        return []


def _pick_installed_ollama_model(preferred):
    """Pick an Ollama model name that is installed locally.

    Preference order:
    1) `preferred` if installed
    2) `gemma:2b` if installed
    3) `llama3.2:3b` if installed
    4) first installed model
    """
    installed = _ollama_list_model_names()
    if not installed:
        return preferred

    preferred = (preferred or "").strip()
    if preferred and preferred in installed:
        return preferred
    if "gemma:2b" in installed:
        return "gemma:2b"
    if "llama3.2:3b" in installed:
        return "llama3.2:3b"
    return installed[0]


def _generate_with_ollama(prompt, max_new_tokens=180, temperature=0.7, top_p=0.9):
    model_name = _pick_installed_ollama_model(_OLLAMA_MODEL)
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": float(temperature),
            "top_p": float(top_p),
            # Ollama uses num_predict
            "num_predict": int(max_new_tokens),
        },
    }
    data = _ollama_post("/api/generate", payload, timeout_seconds=60)
    if isinstance(data, dict) and data.get("error"):
        raise RuntimeError(str(data.get("error")))
    text = data.get("response") if isinstance(data, dict) else None
    return (str(text).strip() if text else "")


def llm_diagnostics():
    """Return basic diagnostics about the LLM pipeline loading status."""
    provider = _LLM_PROVIDER
    if provider not in {"auto", "ollama", "hf"}:
        provider = "auto"

    ollama_ok = None
    ollama_err = None
    installed_models = None
    selected_model = None
    if provider in {"auto", "ollama"}:
        try:
            ollama_ok = _ollama_available()
            if ollama_ok:
                installed_models = _ollama_list_model_names()
                selected_model = _pick_installed_ollama_model(_OLLAMA_MODEL)
        except Exception as exc:
            ollama_ok = False
            ollama_err = str(exc)

    return {
        "provider": provider,
        "hf_model": _LLM_MODEL_NAME,
        "ollama_model": _OLLAMA_MODEL,
        "ollama_selected_model": selected_model,
        "ollama_installed_models": installed_models,
        "ollama_url": _OLLAMA_URL,
        "ollama_available": ollama_ok,
        "ollama_error": ollama_err,
        "hf_loaded": _LLM_PIPELINE is not None,
        "hf_last_error": str(_LLM_LAST_ERROR) if _LLM_LAST_ERROR is not None else None,
    }


_DATASET = None
_VECTORIZER = None
_TFIDF_MATRIX = None


def load_counselling_dataset():
    global _DATASET
    if _DATASET is not None:
        return _DATASET

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    dataset_path = os.path.join(base_dir, "data", "counselling_dataset.csv")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Counselling dataset not found at: {dataset_path}")

    _DATASET = pd.read_csv(dataset_path)

    required_columns = {"input", "response"}
    missing_columns = required_columns - set(_DATASET.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(
            f"counselling_dataset.csv is missing required column(s): {missing}"
        )

    _DATASET = _DATASET.dropna(subset=["input", "response"]).copy()
    _DATASET["input"] = _DATASET["input"].astype(str).str.strip()
    _DATASET["response"] = _DATASET["response"].astype(str).str.strip()
    _DATASET = _DATASET[(_DATASET["input"] != "") & (_DATASET["response"] != "")]

    if _DATASET.empty:
        raise ValueError("counselling_dataset.csv has no usable input/response rows.")

    return _DATASET


def _get_response_index_artifacts():
    global _VECTORIZER, _TFIDF_MATRIX
    dataset = load_counselling_dataset()

    if _VECTORIZER is None or _TFIDF_MATRIX is None:
        _VECTORIZER = TfidfVectorizer()
        _TFIDF_MATRIX = _VECTORIZER.fit_transform(dataset['input'])

    return dataset, _VECTORIZER, _TFIDF_MATRIX

def generate_response(user_input, use_llm=None):
    """
    Generate a counselling-style response.

    Args:
        user_input (str): user text to respond to.
        use_llm (None|bool): If True, force using the LLM and raise on failure.
            If False, skip the LLM and use retrieval. If None (default), try
            LLM when available and fall back to retrieval on failure.

    Returns:
        str: assistant response.

    Raises:
        RuntimeError: if `use_llm` is True but the LLM pipeline is unavailable.
    """
    # Default retrieval-based artifacts.
    dataset, vectorizer, tfidf_matrix = _get_response_index_artifacts()

    # If caller requested retrieval-only, skip LLM entirely.
    if use_llm is False:
        use_llm_effective = False
    elif use_llm is True:
        use_llm_effective = True
    else:
        # Auto: try LLM when possible.
        use_llm_effective = True

    if use_llm_effective:
        prompt = (
            "You are a compassionate counselling assistant for elderly users. "
            "Speak slowly in short, clear sentences; be gentle, respectful, and non-judgmental. "
            "Use simple words, avoid technical terms, and provide comforting, practical guidance. "
            "Keep replies concise (about 2-5 sentences) and prioritize safety and empathy."
            f"\nUser: {user_input}\nAssistant:"
        )

        provider = _LLM_PROVIDER
        if provider not in {"auto", "ollama", "hf"}:
            provider = "auto"

        # Prefer Ollama when configured/available.
        if provider in {"auto", "ollama"}:
            ollama_ok = _ollama_available()
            if ollama_ok:
                try:
                    text = _generate_with_ollama(prompt, max_new_tokens=220, temperature=0.7, top_p=0.9)
                except Exception as exc:
                    # If the user explicitly forces LLM and Ollama is reachable, surface the Ollama error.
                    if use_llm is True:
                        raise RuntimeError(
                            f"Ollama generation failed: {exc}. If the model isn't installed, run `ollama pull {_OLLAMA_MODEL}`."
                        )
                    text = ""

                if text:
                    return text

                if use_llm is True:
                    raise RuntimeError(
                        f"Ollama returned an empty response. Ensure the model is available: `ollama pull {_OLLAMA_MODEL}`."
                    )
            else:
                if provider == "ollama" and use_llm is True:
                    raise RuntimeError(
                        "Ollama is not reachable. Install Ollama and run `ollama serve`, then pull the model (e.g., `ollama pull mistral`)."
                    )

        # HF fallback (only if Ollama wasn't used successfully).
        llm = _load_llm_pipeline()
        if llm is None:
            if use_llm is True:
                raise RuntimeError(
                    "HF LLM pipeline not available. Check `/llm-status` for details (missing deps, model download, OOM). "
                    "If you want an easier local setup on Windows, install Ollama and set EMOTION_RESPONSE_LLM_PROVIDER=ollama."
                )
        else:
            try:
                out = llm(
                    prompt,
                    max_new_tokens=200,
                    do_sample=True,
                    temperature=0.75,
                    top_p=0.92,
                    repetition_penalty=1.08,
                    return_full_text=False,
                )
                if isinstance(out, list) and out:
                    text = out[0].get("generated_text") or out[0].get("text")
                    if text:
                        cleaned = str(text).strip()
                        if "Assistant:" in cleaned:
                            cleaned = cleaned.split("Assistant:", 1)[-1].strip()
                        if cleaned:
                            return cleaned
            except Exception:
                if use_llm is True:
                    raise

    # Retrieval fallback
    user_input_vectorized = vectorizer.transform([user_input])
    similarities = cosine_similarity(user_input_vectorized, tfidf_matrix)
    most_similar_index = similarities.argmax()
    response = dataset['response'][most_similar_index]
    return response