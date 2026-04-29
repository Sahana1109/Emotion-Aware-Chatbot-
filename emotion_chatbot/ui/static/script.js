const micButton = document.getElementById('mic-button');
const chatBox = document.getElementById('chat-box');
const statusText = document.getElementById('status-text');
const emotionBackendSelect = document.getElementById('emotion-backend');
const emotionModelStatus = document.getElementById('emotion-model-status');
const voiceSelect = document.getElementById('voice-select');
const voiceSampleInput = document.getElementById('voice-sample');
const uploadVoiceButton = document.getElementById('upload-voice-button');
const cloneToggle = document.getElementById('use-cloned-voice');
const cloneStatus = document.getElementById('clone-status');
const textInput = document.getElementById('text-input');
const sendButton = document.getElementById('send-button');

let mediaRecorder = null;
let mediaStream = null;
let chunks = [];
let currentAudio = null;
const DEFAULT_REPLY_PLAYBACK_RATE = 1.08;
const CLONED_REPLY_PLAYBACK_RATE = 1.0;

function getEmotionBackend() {
    if (!emotionBackendSelect || !emotionBackendSelect.value) {
        return 'auto';
    }
    return emotionBackendSelect.value;
}

async function loadEmotionModelStatus() {
    if (!emotionModelStatus) {
        return;
    }

    try {
        const res = await fetch('/emotion-model/status');
        const data = await res.json();
        if (!res.ok) {
            throw new Error(data.error || 'Could not fetch emotion model status.');
        }

        const dlReady = data.dl_backend_available ? (data.dl_model_loaded ? 'ready' : 'available') : 'not installed';
        emotionModelStatus.textContent = `Default: ${data.selected_backend_default} | DL: ${dlReady}`;
    } catch (error) {
        emotionModelStatus.textContent = `Status error: ${error.message}`;
    }
}



function playReplyAudio(audioUrl, useClonedVoice = false) {
    if (!audioUrl) {
        return;
    }

    if (currentAudio) {
        currentAudio.pause();
        currentAudio = null;
    }

    currentAudio = new Audio(audioUrl);
    // Keep cloned voice at natural speed to preserve speaker likeness.
    currentAudio.playbackRate = useClonedVoice ? CLONED_REPLY_PLAYBACK_RATE : DEFAULT_REPLY_PLAYBACK_RATE;
    currentAudio.play().catch((error) => {
        addMessage(`Audio playback error: ${error.message}`, 'bot');
    });
}

async function loadVoices() {
    try {
        const res = await fetch('/voices');
        const data = await res.json();
        if (!res.ok || !Array.isArray(data.voices)) {
            throw new Error('Could not load voices.');
        }

        voiceSelect.innerHTML = '';
        data.voices.forEach((voice, index) => {
            const option = document.createElement('option');
            option.value = voice.id;
            option.textContent = voice.name || `Voice ${index + 1}`;
            voiceSelect.appendChild(option);
        });
    } catch (error) {
        addMessage(`Voice list error: ${error.message}`, 'bot');
    }
}

async function sendTextMessage() {
    const text = textInput.value && textInput.value.trim();
    if (!text) return;
    addMessage(text, 'user');
    textInput.value = '';

    try {
        const res = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text, emotion_backend: getEmotionBackend() }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Prediction failed');

        addMessage(`Emotion: ${data.emotion}`, 'emotion');
        addMessage(data.response || 'No response', 'bot');
        if (data.audio_url) playReplyAudio(data.audio_url, Boolean(data.used_cloned_voice));
    } catch (error) {
        addMessage(`Error: ${error.message}`, 'bot');
    }
}

async function loadVoiceCloneStatus() {
    try {
        const res = await fetch('/voice-sample/status');
        const data = await res.json();
        if (!res.ok) {
            throw new Error(data.error || 'Could not fetch voice clone status.');
        }

        if (!data.cloning_available) {
            cloneStatus.textContent = 'Clone model not installed. Install TTS package to enable cloning.';
            cloneToggle.checked = false;
            cloneToggle.disabled = true;
            return;
        }

        if (data.clone_warmup_error) {
            cloneStatus.textContent = `Clone model warmup failed: ${data.clone_warmup_error}`;
        } else if (!data.clone_model_loaded && data.clone_warmup_in_progress) {
            cloneStatus.textContent = 'Clone model is warming up (first time can take a few minutes).';
        } else if (!data.clone_model_loaded) {
            cloneStatus.textContent = 'Clone model is available but not loaded yet (it will warm up on first use).';
        }

        cloneToggle.disabled = !data.uploaded;
        if (data.uploaded) {
            if (data.clone_model_loaded) {
                cloneStatus.textContent = 'Voice sample uploaded. Clone model is ready.';
            } else if (!data.clone_warmup_error && !data.clone_warmup_in_progress) {
                cloneStatus.textContent = 'Voice sample uploaded. Clone model will load on first cloned reply.';
            }
        } else {
            cloneStatus.textContent = 'No custom voice uploaded yet.';
        }
    } catch (error) {
        cloneStatus.textContent = `Status error: ${error.message}`;
    }
}

async function uploadVoiceSample() {
    const file = voiceSampleInput.files && voiceSampleInput.files[0];
    if (!file) {
        addMessage('Please choose a sample voice file first.', 'bot');
        return;
    }

    const formData = new FormData();
    formData.append('sample', file);

    try {
        uploadVoiceButton.disabled = true;
        uploadVoiceButton.textContent = 'Uploading...';

        const res = await fetch('/voice-sample', {
            method: 'POST',
            body: formData,
        });

        const data = await res.json();
        if (!res.ok) {
            throw new Error(data.error || 'Voice sample upload failed.');
        }

        addMessage('Voice sample uploaded successfully.', 'bot');
        await loadVoiceCloneStatus();
        cloneToggle.checked = true;
        cloneToggle.disabled = false;
    } catch (error) {
        addMessage(`Upload Error: ${error.message}`, 'bot');
    } finally {
        uploadVoiceButton.disabled = false;
        uploadVoiceButton.textContent = 'Upload Voice';
    }
}

function addMessage(text, role) {
    const msg = document.createElement('div');
    msg.className = `message ${role}`;
    msg.textContent = text;
    chatBox.appendChild(msg);
    chatBox.scrollTop = chatBox.scrollHeight;
}

function setRecordingState(isRecording) {
    const container = document.querySelector('.mic-wrap');
    container.classList.toggle('recording', isRecording);
    micButton.textContent = isRecording ? '■' : '🎤';
    statusText.textContent = isRecording ? 'Listening...' : 'Tap microphone to speak';
}

async function startRecording() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        addMessage('This browser does not support microphone recording.', 'bot');
        return;
    }

    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    mediaRecorder = new MediaRecorder(mediaStream);
    chunks = [];

    mediaRecorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
            chunks.push(event.data);
        }
    };

    mediaRecorder.onstop = async () => {
        setRecordingState(false);
        statusText.textContent = cloneToggle.checked
            ? 'Processing voice (first cloned reply may take a few minutes)...'
            : 'Processing voice...';

        const audioBlob = new Blob(chunks, { type: 'audio/webm' });
        const formData = new FormData();
        formData.append('audio', audioBlob, 'recording.webm');
        formData.append('voice_id', voiceSelect.value || '');
        formData.append('use_cloned_voice', String(cloneToggle.checked));
        formData.append('emotion_backend', getEmotionBackend());

        try {
            const res = await fetch('/voice', {
                method: 'POST',
                body: formData,
            });

            const data = await res.json();
            if (!res.ok) {
                throw new Error(data.error || 'Voice request failed.');
            }

            addMessage(`You: ${data.transcript}`, 'user');
            addMessage(`Emotion: ${data.emotion}`, 'emotion');
            addMessage(`Bot: ${data.response}`, 'bot');
            playReplyAudio(data.audio_url, Boolean(data.used_cloned_voice));
            statusText.textContent = 'Tap microphone to speak';
        } catch (error) {
            addMessage(`Error: ${error.message}`, 'bot');
            statusText.textContent = 'Tap microphone to speak';
        } finally {
            if (mediaStream) {
                mediaStream.getTracks().forEach((track) => track.stop());
                mediaStream = null;
            }
            mediaRecorder = null;
            chunks = [];
        }
    };

    mediaRecorder.start();
    setRecordingState(true);
}

function stopRecording() {
    if (mediaRecorder && mediaRecorder.state === 'recording') {
        mediaRecorder.stop();
    }
}

micButton.addEventListener('click', async () => {
    try {
        if (mediaRecorder && mediaRecorder.state === 'recording') {
            stopRecording();
        } else {
            await startRecording();
        }
    } catch (error) {
        addMessage(`Mic Error: ${error.message}`, 'bot');
        setRecordingState(false);
    }
});

uploadVoiceButton.addEventListener('click', uploadVoiceSample);

// Wire text send
if (sendButton) sendButton.addEventListener('click', sendTextMessage);
if (textInput) textInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') sendTextMessage();
});

// Elder-friendly: initial welcoming message and focus
window.addEventListener('load', () => {
    try {
        // Friendly counseling-style greeting
        addMessage('Hello, I am your companion. If you want to talk about how you feel, I am listening.', 'bot');
        addMessage('You can press the microphone or type your message in the box below.', 'bot');
        if (textInput) textInput.focus();
    } catch (e) {
        console.warn('Welcome message failed', e);
    }
});

loadVoices();
loadVoiceCloneStatus();
loadEmotionModelStatus();


// Floating sidebar + left-drawer toggle behavior
const floatingSidebar = document.getElementById('floating-sidebar');
const leftDrawer = document.getElementById('left-drawer');
const leftSidebarClose = document.getElementById('left-sidebar-close');
const openReportsButton = document.getElementById('open-reports-button');

function openLeftDrawer() {
    if (!leftDrawer) return;
    leftDrawer.classList.add('open');
    leftDrawer.setAttribute('aria-hidden', 'false');
}

function closeLeftDrawer() {
    if (!leftDrawer) return;
    leftDrawer.classList.remove('open');
    leftDrawer.setAttribute('aria-hidden', 'true');
}

if (floatingSidebar) {
    floatingSidebar.addEventListener('click', () => {
        if (leftDrawer && leftDrawer.classList.contains('open')) closeLeftDrawer();
        else openLeftDrawer();
    });
}

if (leftSidebarClose) {
    leftSidebarClose.addEventListener('click', closeLeftDrawer);
}

if (openReportsButton) {
    openReportsButton.addEventListener('click', () => {
        window.location.href = '/reports';
    });
}
// Theme is handled by /static/theme.js which is safe to include on any page.