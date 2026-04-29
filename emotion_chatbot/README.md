# Emotion-Aware Chatbot

## 1. Problem Statement
Mental health support systems should be available, responsive, and empathetic. This project builds an emotion-aware chatbot that:
- detects user emotion from text,
- generates a context-relevant counselling response,
- supports voice input and spoken output,
- optionally clones a preferred voice for reply audio.

The goal is to combine classical ML (for emotion classification) with modern DL components (for speech tasks) in one practical application.

## 2. Pipeline Diagram

```mermaid
flowchart LR
    A["User Input"] --> B{"Input Type"}
    B -->|"Text"| C["Text Preprocessing\n(lowercase, punctuation removal, stopwords, lemmatization)"]
    B -->|"Voice"| D["Speech-to-Text\nWhisper base"]
    D --> C
  C --> E{"Emotion Backend"}
  E -->|"ML"| E1["TF-IDF + sklearn Classifier"]
  E -->|"DL"| E2["DistilRoBERTa Emotion Classifier"]
  E -->|"Auto"| E3["Try DL then fallback to ML"]
    C --> F["Response Retrieval\nTF-IDF + Cosine Similarity"]
  E1 --> G["Emotion Label + Confidence"]
  E2 --> G
  E3 --> G
    F --> H["Bot Response"]
    H --> I{"Reply Voice"}
    I -->|"System Voice"| J["pyttsx3 TTS"]
    I -->|"Cloned Voice"| K["Coqui XTTS v2"]
    J --> L["Audio Reply"]
    K --> L
    G --> M["UI Output"]
    H --> M
    L --> M
```

## 3. Dataset Details

### 3.1 Emotion Classification Dataset
- Source file: `train.txt` (workspace root)
- Format: `text;emotion` (semicolon-separated)
- Example records:
  - `i didnt feel humiliated;sadness`
  - `im grabbing a minute to post i feel greedy wrong;anger`

### 3.2 Counselling Response Dataset
- Source file: `emotion_chatbot/data/counselling_dataset.csv`
- Columns: `input`, `response`
- Example records:
  - Input: `I feel lonely`
  - Response: `You are not alone. I am here to support you.`

## 4. Model Details (ML + DL)

### 4.1 ML Models Used
- Feature extraction: TF-IDF
- Baseline algorithms:
  - Logistic Regression
  - Support Vector Machine (SVM)
  - Random Forest
- Selection criterion: best test-set accuracy in `train_model.py`

### 4.2 Response Generation Model
- Retrieval-based NLP (not generative)
- TF-IDF vectorization over counselling `input` texts
- Cosine similarity to pick best matching response

### 4.3 DL Models Used
- Emotion Classification (text): `j-hartmann/emotion-english-distilroberta-base`

### 4.4 Speech and Voice Models
- Speech-to-Text: OpenAI Whisper (`base`)
- Voice cloning TTS: Coqui XTTS v2 (`tts_models/multilingual/multi-dataset/xtts_v2`)

### 4.5 Non-DL TTS
- pyttsx3 is used for default offline system voice replies

## 5. Required Dependencies / Libraries

From `emotion_chatbot/requirements.txt`:

- Flask
- scikit-learn
- imbalanced-learn
- nltk
- openai-whisper
- pyttsx3
- matplotlib
- pandas
- numpy
- sounddevice
- imageio-ffmpeg
- coqui-tts
- torch==2.8.0
- torchaudio==2.8.0
- transformers==4.55.4

## 6. Steps to Run the Project

Run all commands from workspace root.

### Step 1: Create virtual environment

```powershell
python -m venv .venv
```

### Step 2: Activate virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```powershell
pip install -r emotion_chatbot\requirements.txt
```

### Step 4: Train emotion classification model

```powershell
python emotion_chatbot\src\train_model.py
```

Expected generated files:
- `emotion_chatbot/models/emotion_model.pkl`
- `emotion_chatbot/models/vectorizer.pkl`

### Step 5: (Optional) Generate model comparison visuals

```powershell
python emotion_chatbot\src\generate_phase2_visuals.py
```

Generated artifacts:
- `emotion_chatbot/reports/phase2/model_comparison.csv`
- `emotion_chatbot/reports/phase2/model_comparison.json`
- `emotion_chatbot/reports/phase2/model_performance_bar_chart.png`
- `emotion_chatbot/reports/phase2/best_model_confusion_matrix.png`

### Step 5.1: Train multiple deep learning models and compare

```powershell
python emotion_chatbot\src\train_multiple_dl_models.py
```

This trains and compares three DL algorithms:
- MeanPool DNN
- TextCNN
- BiLSTM

Generated DL artifacts:
- `emotion_chatbot/reports/phase2/dl_model_comparison.csv`
- `emotion_chatbot/reports/phase2/dl_model_comparison.json`
- `emotion_chatbot/reports/phase2/dl_classification_reports.json`
- `emotion_chatbot/reports/phase2/dl_model_performance_bar_chart.png`
- `emotion_chatbot/reports/phase2/dl_training_curves.png`
- `emotion_chatbot/reports/phase2/dl_best_model_confusion_matrix.png`
- `emotion_chatbot/models/best_dl_model.pt`

### Step 6: Run Flask app

```powershell
$env:PYTHONPATH='emotion_chatbot/src'
python emotion_chatbot\src\main.py
```

Open:
- `http://127.0.0.1:5000`

### Step 6.1: Select emotion backend (ML, DL, Auto)

Set backend globally using environment variable:

```powershell
$env:EMOTION_BACKEND="auto"
python emotion_chatbot\src\main.py
```

Supported values:
- `ml`: classical TF-IDF + sklearn model
- `dl`: transformer-based emotion classifier
- `auto`: try DL first, fallback to ML

You can also pass backend per request:
- JSON endpoints (`/predict`, `/response`): include `emotion_backend`
- Voice endpoint (`/voice`): include form field `emotion_backend`

### Step 7: Debug mode (optional)

Enable:
```powershell
$env:FLASK_DEBUG="true"
python emotion_chatbot\src\main.py
```

Disable:
```powershell
Remove-Item Env:FLASK_DEBUG -ErrorAction SilentlyContinue
python emotion_chatbot\src\main.py
```

### Step 8: Demo integrated ML + DL pipeline (CLI)

```powershell
$env:PYTHONPATH='emotion_chatbot/src'
python emotion_chatbot\src\demo_dl_integration.py --backend auto --text "I feel anxious and lonely"
```

Check backend status API:
- `GET /emotion-model/status`

### Step 9: Live demo from UI

1. Open `http://127.0.0.1:5000`.
2. In "Emotion model backend", select `ml`, `dl`, or `auto`.
3. Use microphone input and observe prediction behavior.
4. Confirm backend readiness in the "Default / DL status" line.

## 7. Sample Output / Screenshots

### 7.1 Evaluation Output (Example)

Best baseline model: Logistic Regression (from project reports).

### 7.2 Saved Visual Artifacts

Model performance chart:

![Model Performance Bar Chart](reports/phase2/model_performance_bar_chart.png)

Best model confusion matrix:

![Best Model Confusion Matrix](reports/phase2/best_model_confusion_matrix.png)

### 7.3 API Sample Output

Sample `POST /predict` response:

```json
{
  "emotion": "sadness",
  "emotion_backend": "dl",
  "emotion_score": 0.991,
  "response": "It's okay to feel sad sometimes. Let's talk about it.",
  "audio_url": "/static/generated_audio/reply_123abc.wav",
  "used_cloned_voice": false
}
```

## 8. Team Member Details

Update this section with your actual team information before submission.

| Name | Roll Number / ID | Role / Contribution |
|---|---|---|
| Member 1 | XXXXX | ML model training, evaluation |
| Member 2 | XXXXX | Backend API, Flask integration |
| Member 3 | XXXXX | Frontend UI, testing, documentation |

## 9. Project Structure

```text
emotion_chatbot/
  data/
    counselling_dataset.csv
  models/
    emotion_model.pkl
    vectorizer.pkl
    voice_samples/
  reports/
    phase2/
  src/
    main.py
    preprocess.py
    emotion_classifier.py
    dl_emotion_classifier.py
    response_generator.py
    speech_to_text.py
    text_to_speech.py
    train_model.py
    generate_phase2_visuals.py
    demo_dl_integration.py
  ui/
    static/
    templates/
  requirements.txt
```

## 10. Notes

- Maximum upload size is 20 MB.
- First-time XTTS voice clone warmup may take several minutes.
- Voice clone requires an uploaded speaker sample.
