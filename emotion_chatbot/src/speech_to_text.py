import whisper
import os
import shutil
import subprocess
import tempfile

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None

_WHISPER_MODEL = None


def ensure_ffmpeg_in_path():
    """Add bundled ffmpeg binary directory to PATH for Whisper audio decoding."""
    if imageio_ffmpeg is None:
        raise RuntimeError(
            "imageio-ffmpeg is not installed. Install it with: pip install imageio-ffmpeg"
        )

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    ffmpeg_dir = os.path.dirname(ffmpeg_exe)
    path_entries = []
    if ffmpeg_dir:
        path_entries.append(ffmpeg_dir)

    # Whisper invokes 'ffmpeg'. Some bundled binaries are versioned and do not
    # expose this exact filename, so create a writable temp alias if needed.
    ffmpeg_alias_dir = None
    if os.path.basename(ffmpeg_exe).lower() != "ffmpeg.exe":
        ffmpeg_alias_dir = os.path.join(tempfile.gettempdir(), "emotion_chatbot_ffmpeg")
        os.makedirs(ffmpeg_alias_dir, exist_ok=True)
        ffmpeg_alias = os.path.join(ffmpeg_alias_dir, "ffmpeg.exe")
        if not os.path.exists(ffmpeg_alias):
            shutil.copyfile(ffmpeg_exe, ffmpeg_alias)
        path_entries.append(ffmpeg_alias_dir)

    current_path = os.environ.get("PATH", "")
    current_parts = current_path.split(os.pathsep) if current_path else []
    for entry in reversed(path_entries):
        if entry and entry not in current_parts:
            current_parts.insert(0, entry)
    os.environ["PATH"] = os.pathsep.join(current_parts)


def _ffmpeg_executable():
    env_path = os.environ.get("FFMPEG_PATH")
    if env_path and os.path.exists(env_path):
        return env_path

    if imageio_ffmpeg is None:
        return "ffmpeg"

    return imageio_ffmpeg.get_ffmpeg_exe()


def _normalize_to_wav_16k_mono(source_path):
    """Convert input audio to 16kHz mono WAV for more reliable Whisper decoding."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        target_path = tmp.name

    cmd = [
        _ffmpeg_executable(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        source_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        target_path,
    ]

    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return target_path
    except subprocess.CalledProcessError as exc:
        stderr_text = ""
        try:
            stderr_text = (exc.stderr or b"").decode(errors="ignore").strip()
        except Exception:
            stderr_text = ""

        try:
            os.remove(target_path)
        except OSError:
            pass

        msg = "ffmpeg failed to decode the uploaded audio"
        if stderr_text:
            msg = f"{msg}: {stderr_text}"
        raise RuntimeError(msg) from exc


def get_whisper_model():
    """Load Whisper model once and reuse it for faster subsequent calls."""
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        _WHISPER_MODEL = whisper.load_model("base")
    return _WHISPER_MODEL


def transcribe_audio_file(audio_path):
    """Transcribe an audio file path into text using Whisper."""
    ensure_ffmpeg_in_path()

    if not audio_path or not os.path.exists(audio_path):
        raise FileNotFoundError("Audio file was not found.")

    try:
        if os.path.getsize(audio_path) < 1024:
            # The browser recorder can sometimes produce an empty/near-empty blob.
            return ""
    except OSError:
        pass

    model = get_whisper_model()
    normalized_path = None
    last_error = None

    try:
        normalized_path = _normalize_to_wav_16k_mono(audio_path)
    except Exception as exc:
        last_error = exc
        normalized_path = None

    try:
        try_paths = [p for p in (normalized_path, audio_path) if p]
        for path in try_paths:
            try:
                result = model.transcribe(path, fp16=False)
                text = result.get("text", "")
                if isinstance(text, str):
                    text = text.strip()
                else:
                    text = str(text).strip()
                if text:
                    return text
            except Exception as exc:
                last_error = exc

        if last_error is not None:
            raise RuntimeError(f"Transcription failed: {last_error}") from last_error
        return ""
    finally:
        if normalized_path and os.path.exists(normalized_path):
            try:
                os.remove(normalized_path)
            except OSError:
                pass