# AI Voice Agent

A real-time voice assistant built with **open-source tools** — no paid APIs required. Speak naturally and get instant voice responses, like talking to Alexa.

## Tech Stack

| Component | Tool | Description |
|-----------|------|-------------|
| **STT** | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Local speech-to-text (OpenAI Whisper) |
| **LLM** | [Ollama](https://ollama.com/) + Mistral | Local large language model |
| **TTS** | [edge-tts](https://github.com/rany2/edge-tts) / [Coqui TTS](https://github.com/coqui-ai/TTS) / pyttsx3 | Text-to-speech (multiple options) |
| **VAD** | [Silero VAD](https://github.com/snakers4/silero-vad) / webrtcvad | Voice activity detection |
| **Realtime** | [LiveKit](https://livekit.io/) | WebRTC-based real-time communication |
| **Web** | [FastAPI](https://fastapi.tiangolo.com/) | Web interface with WebSocket |

## Project Structure

```
ai-agent/
├── web_app.py        # Web UI voice agent (browser-based, push-to-talk)
├── app.py            # Terminal voice agent (always-listening, Alexa-style)
├── agent.py          # LiveKit agent worker (WebRTC-based)
├── client.py         # LiveKit client (streams mic to agent)
├── requirements.txt  # Python dependencies
├── .env              # Environment variables (LiveKit keys)
└── env/              # Conda environment
```

## Prerequisites

- **Python 3.10+**
- **Conda** (for environment management)
- **Ollama** installed and running ([install guide](https://ollama.com/download))
- **Mistral model** pulled in Ollama

## Setup

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd ai-agent
```

### 2. Create and activate conda environment

```bash
conda create -p ./env python=3.10 -y
conda activate ./env
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Pull the Mistral model

```bash
ollama pull mistral
```

### 5. Configure environment variables

Create a `.env` file:

```env
# Local development server
LIVEKIT_URL=ws://localhost:7880
LIVEKIT_API_KEY=devkey
LIVEKIT_API_SECRET=secret

# Cloud (optional — uncomment to use LiveKit Cloud)
# LIVEKIT_URL=wss://your-project.livekit.cloud
# LIVEKIT_API_KEY=your-api-key
# LIVEKIT_API_SECRET=your-api-secret
```

## Usage

### Option 1: Web Interface (Recommended)

The easiest way — works in any browser with a microphone.

```bash
# Terminal 1: Start Ollama
ollama serve

# Terminal 2: Start the web app
conda activate ./env
python web_app.py
```

Open **http://localhost:8000** in your browser.

- **Hold** the mic button to speak
- **Release** to send
- AI transcribes, thinks, and speaks back
- Say **"goodbye"** to end the session

### Option 2: Terminal Agent (Alexa-style)

Always-listening terminal agent — no browser needed.

```bash
# Terminal 1: Start Ollama
ollama serve

# Terminal 2: Run the agent
conda activate ./env
python app.py
```

Just speak naturally — it detects when you start and stop talking.

### Option 3: LiveKit Agent (WebRTC)

Full WebRTC-based agent using LiveKit for real-time audio streaming.

```bash
# Terminal 1: Start Ollama
ollama serve

# Terminal 2: Start LiveKit server
livekit-server --dev

# Terminal 3: Start the agent worker
conda activate ./env
python agent.py dev

# Terminal 4: Join as a client
conda activate ./env
python client.py
```

## Features

- **Real-time voice interaction** — speak and get instant responses
- **100% local & private** — all models run on your machine
- **Multi-turn conversation** — remembers context across turns
- **Voice Activity Detection** — auto-detects speech start/stop
- **Multiple interfaces** — web UI, terminal, or LiveKit WebRTC
- **Natural TTS voices** — edge-tts (neural), Coqui VITS, or system TTS
- **Exit by voice** — say "goodbye", "bye", "exit", or "stop" to end

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `401 invalid API key` | Use `devkey`/`secret` for local LiveKit server |
| Poor transcription | Use Whisper `base` or `small` model instead of `tiny` |
| TTS not speaking after first time | Fixed — pyttsx3 engine re-initializes each call |
| Slow response | Use `tiny` whisper model, or switch to a smaller Ollama model |
| Mic not working in browser | Allow microphone permission, use HTTPS or localhost |

## License

MIT
