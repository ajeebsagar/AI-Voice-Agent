"""
Interactive Web Voice Agent
----------------------------
Browser-based real-time voice agent with push-to-talk.
Uses WebSocket for real-time audio streaming.

Usage:  python web_app.py
Open:   http://localhost:8000
"""

import io
import asyncio
import uuid
import struct
import numpy as np
import wave
import edge_tts
import ollama
from faster_whisper import WhisperModel

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

# -----------------------
# Config
# -----------------------
SAMPLE_RATE = 16000
WHISPER_MODEL = "base"
OLLAMA_MODEL = "mistral"
EDGE_TTS_VOICE = "en-US-JennyNeural"  # fast, natural-sounding

# -----------------------
# Load models at startup
# -----------------------
print("Loading Whisper model...")
whisper_model = WhisperModel(WHISPER_MODEL, compute_type="int8")
print("Models loaded. Starting server...\n")

app = FastAPI(title="Voice Agent")

# Per-session conversation history
sessions: dict[str, list[dict]] = {}

SYSTEM_PROMPT = {
    "role": "system",
    "content": "You are a helpful real-time voice assistant. Reply in 1-2 short sentences maximum. Be direct and conversational."
}

EXIT_WORDS = {"goodbye", "good bye", "bye", "exit", "quit", "stop", "see you"}


def get_history(session_id: str) -> list[dict]:
    if session_id not in sessions:
        sessions[session_id] = [SYSTEM_PROMPT.copy()]
    return sessions[session_id]


def transcribe(audio_bytes: bytes, source_sample_rate: int = 16000) -> str:
    """Transcribe raw 16-bit PCM audio bytes."""
    audio_np = np.frombuffer(audio_bytes, dtype=np.int16)
    audio_float = audio_np.astype(np.float32) / 32768.0

    # Resample to 16000 Hz if needed (whisper expects 16kHz)
    if source_sample_rate != 16000:
        from scipy.signal import resample
        num_samples = int(len(audio_float) * 16000 / source_sample_rate)
        audio_float = resample(audio_float, num_samples).astype(np.float32)

    # beam_size=3 for better accuracy (tradeoff: slightly slower)
    segments, _ = whisper_model.transcribe(
        audio_float,
        beam_size=3,
        language="en",
        vad_filter=True,           # filter out non-speech segments
        vad_parameters=dict(min_silence_duration_ms=300),
    )
    return " ".join(s.text for s in segments).strip()


def ask_llm(text: str, session_id: str) -> str:
    """Get LLM response with conversation history."""
    history = get_history(session_id)
    history.append({"role": "user", "content": text})

    response = ollama.chat(model=OLLAMA_MODEL, messages=history)
    reply = response["message"]["content"].strip()

    history.append({"role": "assistant", "content": reply})

    # Keep history manageable
    if len(history) > 21:
        history[1:] = history[-20:]

    return reply


async def synthesize_speech(text: str) -> bytes:
    """Generate speech audio using edge-tts, return WAV bytes."""
    communicate = edge_tts.Communicate(text, EDGE_TTS_VOICE)

    audio_chunks = []
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_chunks.append(chunk["data"])

    if not audio_chunks:
        return b""

    return b"".join(audio_chunks)


# -----------------------
# WebSocket endpoint
# -----------------------
@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    await websocket.accept()
    print(f"[WS] Client connected: {session_id}")

    try:
        while True:
            # Receive audio data from browser
            raw_data = await websocket.receive_bytes()

            # First 4 bytes = sample rate (int32), rest = PCM audio
            if len(raw_data) < 8:
                continue
            source_sample_rate = struct.unpack('<i', raw_data[:4])[0]
            audio_data = raw_data[4:]
            print(f"[WS] Received {len(audio_data)} bytes, sample_rate={source_sample_rate}")

            # 1. Transcribe
            await websocket.send_json({"type": "status", "message": "Transcribing..."})

            loop = asyncio.get_event_loop()
            text = await loop.run_in_executor(
                None, transcribe, audio_data, source_sample_rate
            )

            if not text or len(text.strip()) < 2:
                await websocket.send_json({"type": "status", "message": "Listening..."})
                continue

            await websocket.send_json({"type": "user_text", "text": text})

            # Check for exit words
            text_lower = text.lower().strip().rstrip(".,!?")
            if any(word in text_lower for word in EXIT_WORDS):
                goodbye_audio = await synthesize_speech("Goodbye! Have a great day!")
                await websocket.send_json({"type": "ai_text", "text": "Goodbye! Have a great day!"})
                if goodbye_audio:
                    await websocket.send_bytes(goodbye_audio)
                await websocket.send_json({"type": "end"})
                break

            # 2. Think
            await websocket.send_json({"type": "status", "message": "Thinking..."})
            reply = await loop.run_in_executor(None, ask_llm, text, session_id)
            await websocket.send_json({"type": "ai_text", "text": reply})

            # 3. Speak — generate audio and send back
            await websocket.send_json({"type": "status", "message": "Speaking..."})
            audio_response = await synthesize_speech(reply)
            if audio_response:
                await websocket.send_bytes(audio_response)

            await websocket.send_json({"type": "status", "message": "Listening..."})

    except WebSocketDisconnect:
        print(f"[WS] Client disconnected: {session_id}")
    except Exception as e:
        print(f"[WS] Error: {e}")
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass

    # Cleanup session
    sessions.pop(session_id, None)


# -----------------------
# Serve the HTML page
# -----------------------
@app.get("/")
async def get_home():
    return HTMLResponse(content=HTML_PAGE)


HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Voice Agent</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }

        body {
            font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
            background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
            min-height: 100vh;
            color: #e0e0e0;
            display: flex;
            flex-direction: column;
            align-items: center;
        }

        .header {
            text-align: center;
            padding: 30px 20px 10px;
        }
        .header h1 {
            font-size: 2rem;
            background: linear-gradient(90deg, #00d2ff, #3a7bd5);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .header p { color: #888; margin-top: 5px; font-size: 0.9rem; }

        .chat-container {
            width: 100%;
            max-width: 700px;
            flex: 1;
            overflow-y: auto;
            padding: 20px;
            display: flex;
            flex-direction: column;
            gap: 12px;
        }

        .message {
            max-width: 80%;
            padding: 12px 18px;
            border-radius: 18px;
            font-size: 0.95rem;
            line-height: 1.5;
            animation: fadeIn 0.3s ease;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .user-msg {
            align-self: flex-end;
            background: linear-gradient(135deg, #3a7bd5, #00d2ff);
            color: #fff;
            border-bottom-right-radius: 4px;
        }

        .ai-msg {
            align-self: flex-start;
            background: rgba(255,255,255,0.08);
            border: 1px solid rgba(255,255,255,0.1);
            border-bottom-left-radius: 4px;
        }

        .controls {
            padding: 20px;
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 12px;
        }

        .mic-btn {
            width: 80px;
            height: 80px;
            border-radius: 50%;
            border: none;
            cursor: pointer;
            font-size: 2rem;
            transition: all 0.3s;
            display: flex;
            align-items: center;
            justify-content: center;
            background: linear-gradient(135deg, #3a7bd5, #00d2ff);
            color: white;
            box-shadow: 0 4px 25px rgba(0, 210, 255, 0.3);
        }

        .mic-btn:hover { transform: scale(1.05); box-shadow: 0 6px 30px rgba(0, 210, 255, 0.5); }
        .mic-btn:active { transform: scale(0.95); }

        .mic-btn.recording {
            background: linear-gradient(135deg, #ff4757, #ff6b81);
            box-shadow: 0 4px 25px rgba(255, 71, 87, 0.5);
            animation: pulse 1.5s infinite;
        }

        .mic-btn.disabled {
            background: #555;
            cursor: not-allowed;
            box-shadow: none;
        }

        @keyframes pulse {
            0%, 100% { box-shadow: 0 4px 25px rgba(255, 71, 87, 0.4); }
            50% { box-shadow: 0 4px 40px rgba(255, 71, 87, 0.8); }
        }

        .status {
            font-size: 0.85rem;
            color: #888;
            min-height: 20px;
        }

        .status.active { color: #00d2ff; }

        .hint {
            font-size: 0.8rem;
            color: #666;
            text-align: center;
            padding-bottom: 15px;
        }

        .visualizer {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 3px;
            height: 30px;
            margin-top: 5px;
        }

        .visualizer .bar {
            width: 4px;
            background: #00d2ff;
            border-radius: 2px;
            transition: height 0.1s;
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>Voice Agent</h1>
        <p>Push to talk — click and hold the mic button</p>
    </div>

    <div class="chat-container" id="chat"></div>

    <div class="controls">
        <div class="status" id="status">Ready</div>
        <div class="visualizer" id="visualizer">
            <div class="bar" style="height: 5px"></div>
            <div class="bar" style="height: 5px"></div>
            <div class="bar" style="height: 5px"></div>
            <div class="bar" style="height: 5px"></div>
            <div class="bar" style="height: 5px"></div>
        </div>
        <button class="mic-btn" id="micBtn">🎤</button>
    </div>

    <div class="hint">Hold mic to speak · Say "goodbye" to end</div>

<script>
const chat = document.getElementById('chat');
const micBtn = document.getElementById('micBtn');
const statusEl = document.getElementById('status');
const bars = document.querySelectorAll('.visualizer .bar');

const sessionId = crypto.randomUUID ? crypto.randomUUID() : Date.now().toString();
const wsUrl = `ws://${location.host}/ws/${sessionId}`;
let ws = null;
let mediaStream = null;
let audioContext = null;
let processor = null;
let isRecording = false;
let audioChunks = [];
let analyser = null;
let animFrame = null;
let actualSampleRate = 16000;

function setStatus(msg, active = false) {
    statusEl.textContent = msg;
    statusEl.className = active ? 'status active' : 'status';
}

function addMessage(text, type) {
    const div = document.createElement('div');
    div.className = `message ${type}-msg`;
    div.textContent = text;
    chat.appendChild(div);
    chat.scrollTop = chat.scrollHeight;
}

function connectWS() {
    ws = new WebSocket(wsUrl);
    ws.binaryType = 'arraybuffer';

    ws.onopen = () => { setStatus('Connected — hold mic to speak', true); };

    ws.onmessage = (event) => {
        if (event.data instanceof ArrayBuffer) {
            // Audio response — play it
            playAudio(event.data);
            return;
        }
        const msg = JSON.parse(event.data);
        switch (msg.type) {
            case 'status':
                setStatus(msg.message, true);
                break;
            case 'user_text':
                addMessage(msg.text, 'user');
                break;
            case 'ai_text':
                addMessage(msg.text, 'ai');
                break;
            case 'end':
                setStatus('Chat ended');
                micBtn.classList.add('disabled');
                break;
            case 'error':
                setStatus('Error: ' + msg.message);
                break;
        }
    };

    ws.onclose = () => { setStatus('Disconnected'); };
    ws.onerror = () => { setStatus('Connection error'); };
}

async function playAudio(arrayBuffer) {
    try {
        setStatus('Speaking...', true);
        const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        const audioBuffer = await audioCtx.decodeAudioData(arrayBuffer);
        const source = audioCtx.createBufferSource();
        source.buffer = audioBuffer;
        source.connect(audioCtx.destination);
        source.onended = () => {
            setStatus('Listening...', true);
            audioCtx.close();
        };
        source.start(0);
    } catch (e) {
        console.error('Audio playback error:', e);
        setStatus('Listening...', true);
    }
}

function animateVisualizer() {
    if (!analyser) return;
    const data = new Uint8Array(analyser.frequencyBinCount);
    analyser.getByteFrequencyData(data);
    const step = Math.floor(data.length / bars.length);
    bars.forEach((bar, i) => {
        const val = data[i * step] || 0;
        bar.style.height = Math.max(4, val / 8) + 'px';
    });
    if (isRecording) animFrame = requestAnimationFrame(animateVisualizer);
}

async function startRecording() {
    if (micBtn.classList.contains('disabled')) return;
    try {
        mediaStream = await navigator.mediaDevices.getUserMedia({
            audio: { sampleRate: 16000, channelCount: 1, echoCancellation: true, noiseSuppression: true }
        });

        audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
        actualSampleRate = audioContext.sampleRate;  // browser may override
        console.log('Actual sample rate:', actualSampleRate);
        const source = audioContext.createMediaStreamSource(mediaStream);

        analyser = audioContext.createAnalyser();
        analyser.fftSize = 256;
        source.connect(analyser);

        // Use ScriptProcessorNode to capture raw PCM
        processor = audioContext.createScriptProcessor(4096, 1, 1);
        audioChunks = [];

        processor.onaudioprocess = (e) => {
            if (!isRecording) return;
            const float32 = e.inputBuffer.getChannelData(0);
            // Convert float32 to int16
            const int16 = new Int16Array(float32.length);
            for (let i = 0; i < float32.length; i++) {
                int16[i] = Math.max(-32768, Math.min(32767, Math.round(float32[i] * 32768)));
            }
            audioChunks.push(int16);
        };

        source.connect(processor);
        processor.connect(audioContext.destination);

        isRecording = true;
        micBtn.classList.add('recording');
        setStatus('Recording...', true);
        animateVisualizer();
    } catch (e) {
        console.error('Mic error:', e);
        setStatus('Microphone access denied');
    }
}

function stopRecording() {
    if (!isRecording) return;
    isRecording = false;
    micBtn.classList.remove('recording');
    cancelAnimationFrame(animFrame);
    bars.forEach(b => b.style.height = '5px');

    // Stop media
    if (processor) { processor.disconnect(); processor = null; }
    if (audioContext) { audioContext.close(); audioContext = null; }
    if (mediaStream) { mediaStream.getTracks().forEach(t => t.stop()); mediaStream = null; }

    if (audioChunks.length === 0) {
        setStatus('Listening...', true);
        return;
    }

    // Merge all chunks into one Int16Array
    const totalLen = audioChunks.reduce((sum, c) => sum + c.length, 0);
    const merged = new Int16Array(totalLen);
    let offset = 0;
    for (const chunk of audioChunks) {
        merged.set(chunk, offset);
        offset += chunk.length;
    }
    audioChunks = [];

    // Skip if too short (< 0.3s)
    if (merged.length < 16000 * 0.3) {
        setStatus('Too short — hold longer', false);
        setTimeout(() => setStatus('Listening...', true), 1500);
        return;
    }

    // Send raw PCM bytes to server with sample rate header (first 4 bytes)
    if (ws && ws.readyState === WebSocket.OPEN) {
        setStatus('Processing...', true);
        const header = new Int32Array([actualSampleRate]);
        const payload = new Uint8Array(header.byteLength + merged.byteLength);
        payload.set(new Uint8Array(header.buffer), 0);
        payload.set(new Uint8Array(merged.buffer), header.byteLength);
        ws.send(payload.buffer);
    }
}

// Push-to-talk: mousedown/up and touch
micBtn.addEventListener('mousedown', (e) => { e.preventDefault(); startRecording(); });
micBtn.addEventListener('mouseup', (e) => { e.preventDefault(); stopRecording(); });
micBtn.addEventListener('mouseleave', (e) => { if (isRecording) stopRecording(); });
micBtn.addEventListener('touchstart', (e) => { e.preventDefault(); startRecording(); });
micBtn.addEventListener('touchend', (e) => { e.preventDefault(); stopRecording(); });

// Connect on load
connectWS();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    import uvicorn
    print("\n" + "=" * 50)
    print("  Voice Agent Web Interface")
    print("  Open: http://localhost:8000")
    print("  Press Ctrl+C to stop")
    print("=" * 50 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)
