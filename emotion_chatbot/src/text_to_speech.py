import pyttsx3
import os
import tempfile
import threading
from collections.abc import Iterable


DEFAULT_PYTTSX3_RATE = 175

try:
    from TTS.api import TTS
except ImportError:
    TTS = None


_CLONE_MODEL = None
_CLONE_WARMUP_LOCK = threading.Lock()
_CLONE_WARMUP_THREAD = None
_CLONE_WARMUP_ERROR = None


def _env_float(name, default):
    try:
        raw = os.environ.get(name)
        if raw is None:
            return float(default)
        return float(raw)
    except Exception:
        return float(default)


def _env_int(name, default):
    try:
        raw = os.environ.get(name)
        if raw is None:
            return int(default)
        return int(raw)
    except Exception:
        return int(default)

def list_available_voices():
    engine = pyttsx3.init()
    voices = engine.getProperty("voices")
    if voices is None:
        voices_list = []
    elif isinstance(voices, list):
        voices_list = voices
    elif isinstance(voices, tuple):
        voices_list = list(voices)
    elif isinstance(voices, Iterable):
        voices_list = list(voices)
    else:
        voices_list = []
    results = []
    for voice in voices_list:
        results.append({"id": voice.id, "name": voice.name})
    engine.stop()
    return results


def cloning_available():
    return TTS is not None


def clone_model_is_loaded():
    return _CLONE_MODEL is not None


def clone_warmup_in_progress():
    return _CLONE_WARMUP_THREAD is not None and _CLONE_WARMUP_THREAD.is_alive()


def get_clone_model():
    global _CLONE_MODEL
    if TTS is None:
        raise RuntimeError(
            "Voice cloning model is not installed. Install package 'TTS' to enable this feature."
        )

    if _CLONE_MODEL is None:
        _CLONE_MODEL = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
    return _CLONE_MODEL


def warmup_clone_model_async():
    """Kick off model download/init in background to avoid first-request hangs."""
    global _CLONE_WARMUP_THREAD, _CLONE_WARMUP_ERROR

    if TTS is None or clone_model_is_loaded():
        return

    with _CLONE_WARMUP_LOCK:
        if _CLONE_WARMUP_THREAD is not None and _CLONE_WARMUP_THREAD.is_alive():
            return

        _CLONE_WARMUP_ERROR = None

        def _runner():
            global _CLONE_WARMUP_ERROR
            try:
                try:
                    print("clone_warmup: starting", flush=True)
                except Exception:
                    pass
                get_clone_model()
                try:
                    print("clone_warmup: ready", flush=True)
                except Exception:
                    pass
            except Exception as exc:
                _CLONE_WARMUP_ERROR = exc
                try:
                    print(f"clone_warmup: failed: {exc}", flush=True)
                except Exception:
                    pass

        _CLONE_WARMUP_THREAD = threading.Thread(target=_runner, daemon=True)
        _CLONE_WARMUP_THREAD.start()


def get_clone_warmup_error():
    return _CLONE_WARMUP_ERROR


def clone_text_to_speech(text, speaker_wav_path, output_path, language="en"):
    if not os.path.exists(speaker_wav_path):
        raise FileNotFoundError("Uploaded speaker voice sample file was not found.")

    model = get_clone_model()

    # Favor speaker similarity over expressive randomness.
    # These can be tuned via env vars without code edits.
    clone_kwargs = {
        "temperature": _env_float("XTTS_TEMPERATURE", 0.30),
        "top_k": _env_int("XTTS_TOP_K", 20),
        "top_p": _env_float("XTTS_TOP_P", 0.65),
        "repetition_penalty": _env_float("XTTS_REPETITION_PENALTY", 6.5),
        "length_penalty": _env_float("XTTS_LENGTH_PENALTY", 1.0),
        # Keep cloned speech at natural pace to better match uploaded voice speed.
        "speed": 1.0,
        "split_sentences": True,
    }

    try:
        model.tts_to_file(
            text=text,
            speaker_wav=speaker_wav_path,
            language=language,
            file_path=output_path,
            **clone_kwargs,
        )
    except TypeError:
        # Fallback for older/newer API shapes that don't accept all kwargs.
        reduced_kwargs = {
            "temperature": clone_kwargs["temperature"],
            "top_k": clone_kwargs["top_k"],
            "top_p": clone_kwargs["top_p"],
            "speed": clone_kwargs["speed"],
        }
        try:
            model.tts_to_file(
                text=text,
                speaker_wav=speaker_wav_path,
                language=language,
                file_path=output_path,
                **reduced_kwargs,
            )
        except TypeError:
            model.tts_to_file(
                text=text,
                speaker_wav=speaker_wav_path,
                language=language,
                file_path=output_path,
            )


def synthesize_to_file(
    text,
    output_path,
    voice_id=None,
    use_cloned_voice=False,
    speaker_wav_path=None,
    language="en",
):
    if use_cloned_voice:
        if not speaker_wav_path:
            raise ValueError(
                "Cloned voice requested but no speaker sample was provided."
            )
        clone_text_to_speech(
            text,
            speaker_wav_path=speaker_wav_path,
            output_path=output_path,
            language=language,
        )
        return

    engine = pyttsx3.init()
    try:
        engine.setProperty("rate", int(os.environ.get("PYTTSX3_RATE", DEFAULT_PYTTSX3_RATE)))
    except Exception:
        # Keep engine default if rate cannot be applied on this platform/voice.
        pass
    if voice_id:
        try:
            engine.setProperty("voice", voice_id)
        except Exception:
            # Keep default voice if requested voice is unavailable.
            pass

    engine.save_to_file(text, output_path)
    engine.runAndWait()
    engine.stop()


def text_to_speech(text, voice_id=None, use_cloned_voice=False, speaker_wav_path=None):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        out_path = tmp.name

    synthesize_to_file(
        text,
        output_path=out_path,
        voice_id=voice_id,
        use_cloned_voice=use_cloned_voice,
        speaker_wav_path=speaker_wav_path,
    )

    if os.path.exists(out_path):
        os.remove(out_path)

if __name__ == "__main__":
    text_to_speech("Hello! How can I assist you today?")