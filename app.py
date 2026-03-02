"""
Real-time Alexa-style Voice Agent
----------------------------------
Continuously listens via microphone, detects when you speak using VAD,
transcribes with faster-whisper, thinks with Ollama, speaks back instantly.
No fixed recording — just talk naturally, and it responds.

Usage:  python app.py
"""

import sys
import collections
import time
import numpy as np
import sounddevice as sd
import webrtcvad
import ollama
from faster_whisper import WhisperModel
import pyttsx3

# -----------------------
# Config
# -----------------------
SAMPLE_RATE = 16000
CHANNELS = 1
FRAME_DURATION_MS = 30
FRAME_SIZE = int(SAMPLE_RATE * FRAME_DURATION_MS / 1000)
VAD_AGGRESSIVENESS = 3     # more aggressive = faster endpoint detection

NUM_PADDING_FRAMES = 10    # ~300ms ring buffer (reduced from 15)
VOICED_RATIO_START = 0.5   # trigger faster
UNVOICED_RATIO_STOP = 0.5  # stop faster

MAX_SPEECH_DURATION = 10

# -----------------------
# Load models
# -----------------------
print("Loading models...")

# Use 'tiny' whisper model for speed (tradeoff: slightly less accurate)
whisper_model = WhisperModel("tiny", compute_type="int8")

# pyttsx3 — uses Windows SAPI (instant, no model loading)
def _init_tts_engine():
    engine = pyttsx3.init()
    engine.setProperty("rate", 185)
    voices = engine.getProperty("voices")
    if len(voices) > 1:
        engine.setProperty("voice", voices[1].id)
    return engine

vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)
print("Models loaded. Ready!\n")

# Conversation history
conversation_history = [
    {"role": "system", "content": "You are a helpful real-time voice assistant like Alexa. Reply in 1-2 short sentences maximum. Be direct."}
]


def transcribe_audio(audio_data: np.ndarray) -> str:
    audio_float = audio_data.astype(np.float32) / 32768.0
    segments, _ = whisper_model.transcribe(audio_float, beam_size=1, language="en")
    return " ".join(s.text for s in segments).strip()


def ask_llm(text: str) -> str:
    conversation_history.append({"role": "user", "content": text})

    # Stream response so we can start speaking the first sentence faster
    full_reply = []
    stream = ollama.chat(
        model="mistral",
        messages=conversation_history,
        stream=True,
    )
    for chunk in stream:
        token = chunk.get("message", {}).get("content", "")
        if token:
            full_reply.append(token)
            sys.stdout.write(token)
            sys.stdout.flush()

    reply = "".join(full_reply).strip()
    print()  # newline after streaming

    conversation_history.append({"role": "assistant", "content": reply})

    if len(conversation_history) > 21:
        conversation_history[1:] = conversation_history[-20:]

    return reply


def speak(text: str):
    """Speak using pyttsx3 (Windows SAPI) — re-init each time to avoid hang."""
    engine = _init_tts_engine()
    engine.say(text)
    engine.runAndWait()
    engine.stop()


def vad_collector():
    ring_buffer = collections.deque(maxlen=NUM_PADDING_FRAMES)
    triggered = False
    voiced_frames = []
    speech_start_time = None

    print("🎤 Listening... (speak naturally)")

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
        blocksize=FRAME_SIZE,
    ) as stream:
        while True:
            data, overflowed = stream.read(FRAME_SIZE)
            frame_bytes = data.tobytes()
            is_speech = vad.is_speech(frame_bytes, SAMPLE_RATE)

            if not triggered:
                ring_buffer.append((data.copy(), is_speech))
                num_voiced = len([f for f, speech in ring_buffer if speech])

                if num_voiced > VOICED_RATIO_START * ring_buffer.maxlen:
                    triggered = True
                    speech_start_time = time.time()
                    sys.stdout.write("🗣️  Speech detected... ")
                    sys.stdout.flush()
                    voiced_frames.extend(f for f, s in ring_buffer)
                    ring_buffer.clear()
            else:
                voiced_frames.append(data.copy())
                ring_buffer.append((data.copy(), is_speech))
                num_unvoiced = len([f for f, speech in ring_buffer if not speech])

                elapsed = time.time() - speech_start_time
                if elapsed > MAX_SPEECH_DURATION:
                    print(f"(max duration reached)")
                    triggered = False
                    audio = np.concatenate(voiced_frames, axis=0).flatten()
                    voiced_frames.clear()
                    ring_buffer.clear()
                    yield audio
                elif num_unvoiced > UNVOICED_RATIO_STOP * ring_buffer.maxlen:
                    print(f"(done, {elapsed:.1f}s)")
                    triggered = False
                    audio = np.concatenate(voiced_frames, axis=0).flatten()
                    voiced_frames.clear()
                    ring_buffer.clear()
                    yield audio


def main():
    print("=" * 50)
    print("  Real-Time Voice Agent (Alexa-style)")
    print("  Speak naturally — I'm always listening!")
    print("  Say 'goodbye' to end the chat")
    print("  Press Ctrl+C to quit")
    print("=" * 50)
    print()

    EXIT_WORDS = {"goodbye", "good bye", "bye", "exit", "quit", "stop", "see you"}

    try:
        for audio_chunk in vad_collector():
            duration = len(audio_chunk) / SAMPLE_RATE
            if duration < 0.3:
                print("   (too short, ignoring)")
                print("\n🎤 Listening...")
                continue

            # 1. Transcribe
            t0 = time.time()
            text = transcribe_audio(audio_chunk)
            t_stt = time.time() - t0

            if not text or len(text.strip()) < 2:
                print("   (empty, ignoring)")
                print("\n🎤 Listening...")
                continue

            print(f"   You: {text}  ({t_stt:.1f}s)")

            # Check for exit words
            text_lower = text.lower().strip().rstrip(".,!?")
            if any(word in text_lower for word in EXIT_WORDS):
                speak("Goodbye! Have a great day!")
                print("\n👋 Chat ended.")
                break

            # 2. Think (streams to stdout)
            t0 = time.time()
            sys.stdout.write("   AI: ")
            reply = ask_llm(text)
            t_llm = time.time() - t0
            print(f"   ({t_llm:.1f}s)")

            # 3. Speak
            t0 = time.time()
            speak(reply)
            t_tts = time.time() - t0
            print(f"   [STT:{t_stt:.1f}s LLM:{t_llm:.1f}s TTS:{t_tts:.1f}s]")

            print("\n🎤 Listening...")

    except KeyboardInterrupt:
        print("\n\nGoodbye! 👋")


if __name__ == "__main__":
    main()