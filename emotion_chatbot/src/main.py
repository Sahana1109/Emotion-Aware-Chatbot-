from flask import Flask, request, jsonify, render_template
import os
import tempfile
import subprocess
import uuid
import time
from datetime import datetime
import importlib

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Ensure model caches are writable (Coqui TTS / transformers / HF Hub).
# Some environments set HF caches to non-writable drives which can make the first
# model download appear to "hang".
_HF_HOME = os.path.join(BASE_DIR, ".cache", "huggingface")
try:
    os.makedirs(_HF_HOME, exist_ok=True)
except OSError:
    pass

os.environ.setdefault("HF_HOME", _HF_HOME)
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.path.join(_HF_HOME, "hub"))
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(_HF_HOME, "transformers"))

from preprocess import preprocess_text
from emotion_classifier import predict_emotion
from response_generator import generate_response
from text_to_speech import (
    synthesize_to_file,
    list_available_voices,
    cloning_available,
    clone_model_is_loaded,
    warmup_clone_model_async,
    get_clone_warmup_error,
    clone_warmup_in_progress,
)
from speech_to_text import transcribe_audio_file
from emotion_tracker import EmotionTracker

_dl_module = importlib.import_module("dl_emotion_classifier")
predict_emotion_dl = _dl_module.predict_emotion_dl
dl_model_is_loaded = _dl_module.dl_model_is_loaded
dl_backend_available = _dl_module.dl_backend_available
try:
    # Import symbols but keep the original names untouched to preserve typing.
    from best_dl_predictor import available as best_dl_available, predict as predict_best_dl
    # Provide a callable wrapper that is safe regardless of the imported symbol's type.
    if callable(best_dl_available):
        _best_dl_available_fn = best_dl_available
    else:
        _best_dl_available_fn = (lambda v=bool(best_dl_available): (lambda: v))()
except Exception:
    # If the helper is unavailable, provide fallbacks.
    def predict_best_dl(text):
        # Match the real predictor signature: return (label, score).
        return (None, None)

    _best_dl_available_fn = lambda: False

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "ui", "templates"),
    static_folder=os.path.join(BASE_DIR, "ui", "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

VOICE_SAMPLE_DIR = os.path.join(BASE_DIR, "models", "voice_samples")
VOICE_SAMPLE_PATH = os.path.join(VOICE_SAMPLE_DIR, "uploaded_speaker.wav")
os.makedirs(VOICE_SAMPLE_DIR, exist_ok=True)

AUDIO_OUT_DIR = os.path.join(BASE_DIR, "ui", "static", "generated_audio")
os.makedirs(AUDIO_OUT_DIR, exist_ok=True)

# Initialize emotion tracker (stores DB at <BASE_DIR>/models/emotions.db)
_emotion_tracker = EmotionTracker(os.path.join(BASE_DIR, "models", "emotions.db"))


def _ffmpeg_executable():
    env_path = os.environ.get("FFMPEG_PATH")
    if env_path and os.path.exists(env_path):
        return env_path

    try:
        import imageio_ffmpeg as ffmpeg

        return ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def _normalize_voice_sample_to_wav(source_path, target_path):
    cmd = [
        _ffmpeg_executable(),
        "-y",
        "-i",
        source_path,
        "-ac",
        "1",
        "-ar",
        "24000",
        target_path,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _parse_bool(value, default=False):
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return value != 0

    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "on"}:
        return True
    if text in {"false", "0", "no", "n", "off", ""}:
        return False
    return default


def _json_body():
    data = request.get_json(silent=True)
    if isinstance(data, dict):
        return data
    return {}


def _resolve_emotion_backend(value):
    backend = str(value or "").strip().lower()
    if not backend:
        # If a local best DL model exists, prefer it as the default backend.
        env_default = os.environ.get("EMOTION_BACKEND")
        if env_default:
            backend = str(env_default).strip().lower()
        else:
            backend = "dl" if _best_dl_available_fn() else "ml"

    if backend in {"ml", "dl", "auto"}:
        return backend
    return "ml"


def _predict_emotion_with_backend(text, backend):
    selected_backend = _resolve_emotion_backend(backend)
    if selected_backend == "dl":
        # Prefer the local best DL model when available; otherwise use HF pipeline.
        if _best_dl_available_fn():
            try:
                label, score = predict_best_dl(text)
                return label, "dl", score
            except Exception:
                pass

        label, score = predict_emotion_dl(text)
        return label, "dl", score

    if selected_backend == "auto":
        # Try the best local DL first, then HF DL, then ML.
        if _best_dl_available_fn():
            try:
                label, score = predict_best_dl(text)
                return label, "dl", score
            except Exception:
                pass

        try:
            label, score = predict_emotion_dl(text)
            return label, "dl", score
        except Exception:
            label = predict_emotion(text)
            return label, "ml", None

    # ML fallback
    label = predict_emotion(text)
    return label, "ml", None


def _cleanup_old_audio_files(max_age_seconds=900, max_files=60):
    now = time.time()
    files = []

    for name in os.listdir(AUDIO_OUT_DIR):
        path = os.path.join(AUDIO_OUT_DIR, name)
        if not os.path.isfile(path):
            continue

        try:
            mtime = os.path.getmtime(path)
        except OSError:
            continue

        files.append((path, mtime))

    # Remove expired files first.
    for path, mtime in files:
        if now - mtime > max_age_seconds:
            try:
                os.remove(path)
            except OSError:
                pass

    # Enforce a hard cap so the folder never grows without bound.
    fresh_files = []
    for name in os.listdir(AUDIO_OUT_DIR):
        path = os.path.join(AUDIO_OUT_DIR, name)
        if os.path.isfile(path):
            try:
                fresh_files.append((path, os.path.getmtime(path)))
            except OSError:
                continue

    if len(fresh_files) <= max_files:
        return

    fresh_files.sort(key=lambda item: item[1])
    for path, _ in fresh_files[: len(fresh_files) - max_files]:
        try:
            os.remove(path)
        except OSError:
            pass


def _synthesize_reply_audio(response_text, voice_id=None, use_cloned_voice=False):
    _cleanup_old_audio_files()
    out_name = f"reply_{uuid.uuid4().hex}.wav"
    out_path = os.path.join(AUDIO_OUT_DIR, out_name)

    synthesize_to_file(
        response_text,
        output_path=out_path,
        voice_id=voice_id,
        use_cloned_voice=use_cloned_voice,
        speaker_wav_path=VOICE_SAMPLE_PATH if os.path.exists(VOICE_SAMPLE_PATH) else None,
    )
    return f"/static/generated_audio/{out_name}"

@app.route('/')
def index():
    return render_template('index.html')


@app.errorhandler(413)
def request_entity_too_large(_error):
    return jsonify({"error": "Uploaded file is too large. Maximum allowed size is 20 MB."}), 413


def process_user_text(text, voice_id=None, use_cloned_voice=False, emotion_backend=None, user_id=None, use_llm=None):
    t0 = time.time()
    preprocessed_text = preprocess_text(text)
    # Emotion classifier runs on raw text to preserve sentiment cues.
    emotion, used_backend, emotion_score = _predict_emotion_with_backend(
        text,
        backend=emotion_backend,
    )
    response = generate_response(preprocessed_text, use_llm=use_llm)
    audio_url = _synthesize_reply_audio(
        response,
        voice_id=voice_id,
        use_cloned_voice=use_cloned_voice,
    )
    try:
        print(
            f"process_user_text: total={(time.time() - t0):.2f}s, cloned={bool(use_cloned_voice)}, emotion_backend={used_backend}",
            flush=True,
        )
    except Exception:
        pass
    try:
        # Record the prediction for later analysis. Ensure label is a string (DB requires text).
        if isinstance(emotion, str):
            label_for_db = emotion
        else:
            label_for_db = str(emotion) if emotion is not None else "unknown"
        _emotion_tracker.record_emotion(text=text, label=label_for_db, backend=used_backend, score=emotion_score, user_id=user_id)
    except Exception:
        # Don't let tracking failures affect the main flow.
        pass
    return {
        "emotion": emotion,
        "emotion_backend": used_backend,
        "emotion_score": emotion_score,
        "response": response,
        "audio_url": audio_url,
        "used_cloned_voice": bool(use_cloned_voice),
    }


@app.route('/voices', methods=['GET'])
def voices():
    return jsonify({"voices": list_available_voices()})


@app.route('/voice-sample/status', methods=['GET'])
def voice_sample_status():
    warmup_error = get_clone_warmup_error()
    return jsonify(
        {
            "uploaded": os.path.exists(VOICE_SAMPLE_PATH),
            "cloning_available": cloning_available(),
            "clone_model_loaded": clone_model_is_loaded(),
            "clone_warmup_in_progress": clone_warmup_in_progress(),
            "clone_warmup_error": str(warmup_error) if warmup_error is not None else None,
        }
    )


@app.route('/emotion-model/status', methods=['GET'])
def emotion_model_status():
    return jsonify(
        {
            "selected_backend_default": _resolve_emotion_backend(None),
            "dl_backend_available": dl_backend_available(),
            "dl_model_loaded": dl_model_is_loaded(),
            "ml_backend_available": True,
        }
    )


@app.route('/reports/daily', methods=['GET'])
def reports_daily():
    # Query param: ?date=YYYY-MM-DD (defaults to today)
    qdate = request.args.get('date')
    user_id = request.args.get('user_id')
    try:
        report = _emotion_tracker.get_daily_report(qdate, user_id=user_id)
        return jsonify(report)
    except Exception as exc:
        return jsonify({"error": f"Could not generate daily report: {str(exc)}"}), 500


@app.route('/reports/purge', methods=['POST'])
def reports_purge():
    data = _json_body()
    days = int(data.get('days') or 0)
    if days <= 0:
        return jsonify({"error": "Invalid days parameter"}), 400
    try:
        deleted = _emotion_tracker.purge_older_than(days)
        return jsonify({"deleted_rows": deleted})
    except Exception as exc:
        return jsonify({"error": f"Purge failed: {str(exc)}"}), 500


@app.route('/reports', methods=['GET'])
def reports_ui():
    return render_template('reports.html')


@app.route('/reports/monthly', methods=['GET'])
def reports_monthly():
    # Query params: ?year=YYYY&month=MM (defaults to current year/month)
    try:
        year = int(request.args.get('year') or datetime.utcnow().year)
        month = int(request.args.get('month') or datetime.utcnow().month)
    except Exception:
        return jsonify({"error": "Invalid year or month parameters."}), 400

    try:
        report = _emotion_tracker.get_monthly_report(year, month, user_id=request.args.get('user_id'))
        return jsonify(report)
    except Exception as exc:
        return jsonify({"error": f"Could not generate monthly report: {str(exc)}"}), 500


@app.route('/llm-status', methods=['GET'])
def llm_status():
    try:
        # Lazy import to avoid adding transformers as a hard dependency at module import time.
        from response_generator import _load_llm_pipeline, llm_diagnostics

        # Avoid accidental multi-GB downloads on status checks.
        # Pass `?load=1` to explicitly attempt loading the HF model.
        load = _parse_bool(request.args.get('load'), default=False)
        if load:
            _load_llm_pipeline()
        return jsonify(llm_diagnostics())
    except Exception as exc:
        return jsonify({"model": None, "loaded": False, "error": str(exc)}), 200


@app.route('/voice-sample', methods=['POST'])
def upload_voice_sample():
    sample_file = request.files.get('sample')
    if sample_file is None:
        return jsonify({"error": "Voice sample file is required with form field 'sample'."}), 400

    suffix = os.path.splitext(sample_file.filename or "sample.wav")[1].lower()
    if suffix not in {".wav", ".mp3", ".m4a", ".webm", ".ogg"}:
        return jsonify({"error": "Unsupported file type. Upload wav, mp3, m4a, webm, or ogg."}), 400

    temp_source_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            sample_file.save(tmp.name)
            temp_source_path = tmp.name

        _normalize_voice_sample_to_wav(temp_source_path, VOICE_SAMPLE_PATH)

        if cloning_available():
            warmup_clone_model_async()

        return jsonify(
            {
                "message": "Voice sample uploaded and normalized successfully.",
                "cloning_available": cloning_available(),
                "uploaded": True,
                "cloning_warming_up": cloning_available() and not clone_model_is_loaded(),
            }
        )
    except subprocess.CalledProcessError:
        return jsonify({"error": "Failed to process voice sample with ffmpeg."}), 500
    except Exception as exc:
        return jsonify({"error": f"Voice sample upload failed: {str(exc)}"}), 500
    finally:
        if temp_source_path and os.path.exists(temp_source_path):
            try:
                os.remove(temp_source_path)
            except OSError:
                pass

@app.route('/predict', methods=['POST'])
def predict():
    data = _json_body()
    text = data.get('text', '')
    voice_id = data.get('voice_id')
    user_id = data.get('user_id')
    # use_llm: optional tri-state. If present, force True/False; if absent, allow auto behavior.
    use_llm = None
    if 'use_llm' in data:
        use_llm = _parse_bool(data.get('use_llm'))
    use_cloned_voice = _parse_bool(data.get('use_cloned_voice', False))
    emotion_backend = _resolve_emotion_backend(data.get('emotion_backend'))
    if not text.strip():
        return jsonify({"error": "Text is required."}), 400

    try:
        result = process_user_text(
            text,
            voice_id=voice_id,
            use_cloned_voice=use_cloned_voice,
            emotion_backend=emotion_backend,
            user_id=user_id,
            use_llm=use_llm,
        )
        return jsonify(result)
    except RuntimeError as exc:
        # Common case: forcing LLM while model is gated or user isn't logged in.
        try:
            from response_generator import llm_diagnostics

            status = llm_diagnostics()
        except Exception:
            status = None
        return jsonify({"error": str(exc), "llm_status": status}), 503


@app.route('/response', methods=['POST'])
def response():
    data = _json_body()
    text = data.get('text', '')
    voice_id = data.get('voice_id')
    user_id = data.get('user_id')
    use_llm = None
    if 'use_llm' in data:
        use_llm = _parse_bool(data.get('use_llm'))
    use_cloned_voice = _parse_bool(data.get('use_cloned_voice', False))
    emotion_backend = _resolve_emotion_backend(data.get('emotion_backend'))
    if not text.strip():
        return jsonify({"error": "Text is required."}), 400

    try:
        result = process_user_text(
            text,
            voice_id=voice_id,
            use_cloned_voice=use_cloned_voice,
            emotion_backend=emotion_backend,
            user_id=user_id,
            use_llm=use_llm,
        )
        return jsonify(result)
    except RuntimeError as exc:
        try:
            from response_generator import llm_diagnostics

            status = llm_diagnostics()
        except Exception:
            status = None
        return jsonify({"error": str(exc), "llm_status": status}), 503


@app.route('/voice', methods=['POST'])
def voice():
    audio_file = request.files.get('audio')
    voice_id = request.form.get('voice_id')
    use_cloned_voice = _parse_bool(request.form.get('use_cloned_voice', 'false'))
    emotion_backend = _resolve_emotion_backend(request.form.get('emotion_backend'))
    if audio_file is None:
        return jsonify({"error": "Audio file is required with form field 'audio'."}), 400

    suffix = os.path.splitext(audio_file.filename or "audio.webm")[1] or ".webm"
    temp_path = None

    try:
        t0 = time.time()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            audio_file.save(tmp.name)
            temp_path = tmp.name

        try:
            size_bytes = os.path.getsize(temp_path)
        except OSError:
            size_bytes = -1

        try:
            print(
                f"/voice: received suffix={suffix}, bytes={size_bytes}, cloned={bool(use_cloned_voice)}",
                flush=True,
            )
        except Exception:
            pass

        transcript = transcribe_audio_file(temp_path)
        if not transcript:
            return (
                jsonify(
                    {
                        "error": "Could not transcribe audio. Please speak for 1-2 seconds and ensure the browser has microphone permission, then try again.",
                    }
                ),
                400,
            )

        # If user asked for cloning, avoid a "stuck" UX during first-time model download.
        # The model is warmed up after voice-sample upload; if it's still not ready,
        # return a fast, actionable response.
        if use_cloned_voice and os.path.exists(VOICE_SAMPLE_PATH) and not clone_model_is_loaded():
            warmup_clone_model_async()
            warmup_err = get_clone_warmup_error()
            suffix_msg = ""
            if warmup_err is not None:
                suffix_msg = f" Warmup error: {warmup_err}"
            return (
                jsonify(
                    {
                        "error": "Voice cloning model is warming up (first time can take a few minutes to download). If it keeps returning, check the terminal running Flask: Coqui may be waiting for a one-time CPML license prompt (type 'y' then Enter). After that, wait for the download to finish and try again." + suffix_msg,
                    }
                ),
                503,
            )

        try:
            print(f"/voice: transcribed in {(time.time() - t0):.2f}s", flush=True)
        except Exception:
            pass

        user_id = request.form.get('user_id')
        use_llm = None
        if 'use_llm' in request.form:
            use_llm = _parse_bool(request.form.get('use_llm'))
        try:
            result = process_user_text(
                transcript,
                voice_id=voice_id,
                use_cloned_voice=use_cloned_voice,
                emotion_backend=emotion_backend,
                user_id=user_id,
                use_llm=use_llm,
            )
            return jsonify({"transcript": transcript, **result})
        except RuntimeError as exc:
            try:
                from response_generator import llm_diagnostics

                status = llm_diagnostics()
            except Exception:
                status = None
            return jsonify({"error": str(exc), "llm_status": status}), 503
    except Exception as exc:
        return jsonify({"error": f"Voice processing failed: {str(exc)}"}), 500
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass

if __name__ == "__main__":
    debug_mode = _parse_bool(os.environ.get("FLASK_DEBUG", "false"))
    app.run(debug=debug_mode)