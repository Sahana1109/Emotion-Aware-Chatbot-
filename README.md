# Emotion-Aware Chatbot (Workspace)

This repository contains an emotion-aware chatbot that detects user emotion from text or speech, generates context-aware counselling responses, and can synthesize replies using either the system TTS voice or a cloned voice (Coqui XTTS v2).

Quick links
- Project UI and server: [emotion_chatbot/src/main.py](emotion_chatbot/src/main.py#L1)
- Detailed chatbot README: [emotion_chatbot/README.md](emotion_chatbot/README.md#L1)

Quick start
1. Create and activate a virtual environment from the workspace root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r emotion_chatbot\requirements.txt
```

3. Run the Flask app:

```powershell
$env:PYTHONPATH='emotion_chatbot/src'
python emotion_chatbot\src\main.py
```

4. Open the UI at `http://127.0.0.1:5000` and follow the on-screen controls.

Voice cloning (Coqui XTTS v2)
- The project supports voice cloning using Coqui XTTS v2 when the `TTS` package is installed (`coqui-tts` on PyPI).
- Upload a speaker sample in the UI (wav/mp3/m4a/webm/ogg). The server normalizes the sample and stores it at `emotion_chatbot/models/voice_samples/uploaded_speaker.wav`.
- On first use the XTTS model will warm up/download which can take several minutes. The server exposes `/voice-sample/status` to inspect warmup state and errors.

Command-line checks
- Upload a sample:

```powershell
curl -X POST -F "sample=@C:\path\to\speaker.wav" http://127.0.0.1:5000/voice-sample
```

- Check clone status:

```powershell
curl http://127.0.0.1:5000/voice-sample/status
```

- Request a cloned reply (JSON):

```powershell
curl -X POST -H "Content-Type: application/json" -d "{\"text\":\"Hello\",\"use_cloned_voice\":true}" http://127.0.0.1:5000/predict
```

Troubleshooting
- If cloning is unavailable (`cloning_available: false`): ensure `coqui-tts` is installed in the active environment: `pip install coqui-tts`.
- On first Coqui run you may see a CPML license prompt in the terminal — type `y` then Enter to continue the one-time acceptance and allow model downloads.
- If model downloads hang, ensure the cache paths are writable. The app sets HF cache under `emotion_chatbot/.cache`; verify permissions.
- Ensure `ffmpeg` is available (the app uses `imageio-ffmpeg`) for normalizing uploaded samples.
- If cloned speech sounds poor, try a clearer or slightly longer speaker sample (1–5 seconds recommended).

Where to look next
- Voice/TTS implementation: [emotion_chatbot/src/text_to_speech.py](emotion_chatbot/src/text_to_speech.py#L1)
- Voice upload & status endpoints: [emotion_chatbot/src/main.py](emotion_chatbot/src/main.py#L240-L320)
- UI clone controls: [emotion_chatbot/ui/static/script.js](emotion_chatbot/ui/static/script.js#L1-L40)

If you'd like, I can also update `emotion_chatbot/README.md` with the same voice-cloning troubleshooting notes or add a small CLI script to exercise the clone endpoints.