from dotenv import load_dotenv
import os
import io
import uuid
import asyncio
import numpy as np

import ollama
from faster_whisper import WhisperModel
from TTS.api import TTS as CoquiTTS

from livekit import rtc
from livekit.agents import AutoSubscribe, JobContext, WorkerOptions, cli
from livekit.agents.voice_assistant import VoiceAssistant
from livekit.agents import stt as stt_module
from livekit.agents import llm as llm_module
from livekit.agents import tts as tts_module
from livekit.agents import utils as agents_utils
from livekit.plugins.silero import VAD


# -----------------------
# Load ENV
# -----------------------
load_dotenv()

LIVEKIT_URL = os.getenv("LIVEKIT_URL")
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")


# ===========================================================
# Custom STT: faster-whisper
# ===========================================================
class WhisperSTT(stt_module.STT):
    def __init__(self, model_size: str = "base", compute_type: str = "int8"):
        super().__init__(
            capabilities=stt_module.STTCapabilities(
                streaming=False,
                interim_results=False,
            )
        )
        self._model = WhisperModel(model_size, compute_type=compute_type)

    async def _recognize_impl(
        self,
        buffer: agents_utils.AudioBuffer,
        *,
        language: str | None,
        conn_options,
    ) -> stt_module.SpeechEvent:
        # Convert AudioBuffer to numpy array for faster-whisper
        if isinstance(buffer, list):
            frame = rtc.combine_audio_frames(buffer)
        else:
            frame = buffer

        # AudioFrame stores int16 PCM data
        audio_data = np.frombuffer(frame.data, dtype=np.int16)
        audio_float = audio_data.astype(np.float32) / 32768.0

        # Run transcription in a thread to avoid blocking the event loop
        loop = asyncio.get_event_loop()
        segments, _ = await loop.run_in_executor(
            None,
            lambda: self._model.transcribe(
                audio_float,
                language=language,
                beam_size=1,
            ),
        )
        text = " ".join([s.text for s in segments]).strip()
        print(f"[STT] USER: {text}")

        return stt_module.SpeechEvent(
            type=stt_module.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[
                stt_module.SpeechData(
                    language=language or "en",
                    text=text,
                )
            ],
        )


# ===========================================================
# Custom LLM: Ollama
# ===========================================================
class OllamaLLMStream(llm_module.LLMStream):
    """Streams Ollama responses as ChatChunks."""

    def __init__(self, *, olm_model: str, llm_instance, chat_ctx, fnc_ctx, conn_options):
        super().__init__(
            llm=llm_instance,
            chat_ctx=chat_ctx,
            fnc_ctx=fnc_ctx,
            conn_options=conn_options,
        )
        self._model = olm_model

    async def _run(self) -> None:
        # Build messages list from ChatContext
        messages = []
        for msg in self._chat_ctx.messages:
            content = ""
            if isinstance(msg.content, str):
                content = msg.content
            elif isinstance(msg.content, list):
                content = " ".join(
                    c for c in msg.content if isinstance(c, str)
                )
            messages.append({"role": msg.role, "content": content})

        request_id = str(uuid.uuid4())
        loop = asyncio.get_event_loop()

        # Stream from Ollama in a thread
        def _stream():
            return ollama.chat(
                model=self._model,
                messages=messages,
                stream=True,
            )

        stream = await loop.run_in_executor(None, _stream)

        full_reply = []
        for chunk in stream:
            token = chunk.get("message", {}).get("content", "")
            if token:
                full_reply.append(token)
                self._event_ch.send_nowait(
                    llm_module.ChatChunk(
                        request_id=request_id,
                        choices=[
                            llm_module.Choice(
                                delta=llm_module.ChoiceDelta(
                                    role="assistant",
                                    content=token,
                                ),
                                index=0,
                            )
                        ],
                    )
                )

        print(f"[LLM] AI: {''.join(full_reply)}")


class OllamaLLM(llm_module.LLM):
    def __init__(self, model: str = "mistral"):
        super().__init__()
        self._model = model

    def chat(
        self,
        *,
        chat_ctx: llm_module.ChatContext,
        conn_options=None,
        fnc_ctx=None,
        temperature=None,
        n=None,
        parallel_tool_calls=None,
        tool_choice=None,
    ) -> OllamaLLMStream:
        from livekit.agents import DEFAULT_API_CONNECT_OPTIONS

        if conn_options is None:
            conn_options = DEFAULT_API_CONNECT_OPTIONS

        return OllamaLLMStream(
            olm_model=self._model,
            llm_instance=self,
            chat_ctx=chat_ctx,
            fnc_ctx=fnc_ctx,
            conn_options=conn_options,
        )


# ===========================================================
# Custom TTS: Coqui TTS
# ===========================================================
COQUI_SAMPLE_RATE = 22050


class CoquiChunkedStream(tts_module.ChunkedStream):
    """Synthesizes audio using Coqui TTS."""

    def __init__(self, *, tts_instance, input_text: str, coqui_model):
        super().__init__(tts=tts_instance, input_text=input_text)
        self._coqui = coqui_model

    async def _run(self) -> None:
        loop = asyncio.get_event_loop()
        wav = await loop.run_in_executor(
            None,
            lambda: self._coqui.tts(self._input_text),
        )

        # Coqui returns a list of floats in [-1, 1]
        audio_np = np.array(wav, dtype=np.float32)
        audio_int16 = (audio_np * 32767).astype(np.int16)
        audio_bytes = audio_int16.tobytes()

        frame = rtc.AudioFrame(
            data=audio_bytes,
            sample_rate=COQUI_SAMPLE_RATE,
            num_channels=1,
            samples_per_channel=len(audio_int16),
        )

        self._event_ch.send_nowait(
            tts_module.SynthesizedAudio(
                frame=frame,
                request_id=str(uuid.uuid4()),
            )
        )


class CoquiTTSPlugin(tts_module.TTS):
    def __init__(self, model_name: str = "tts_models/en/ljspeech/tacotron2-DDC"):
        super().__init__(
            capabilities=tts_module.TTSCapabilities(streaming=False),
            sample_rate=COQUI_SAMPLE_RATE,
            num_channels=1,
        )
        self._coqui = CoquiTTS(model_name)

    def synthesize(self, text: str, *, conn_options=None) -> CoquiChunkedStream:
        return CoquiChunkedStream(
            tts_instance=self,
            input_text=text,
            coqui_model=self._coqui,
        )


# -----------------------
# Entry Point
# -----------------------
async def entrypoint(ctx: JobContext):
    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)

    vad = VAD.load()
    whisper_stt = WhisperSTT(model_size="tiny")
    ollama_llm = OllamaLLM(model="mistral")
    coqui_tts = CoquiTTSPlugin(model_name="tts_models/en/ljspeech/vits")

    initial_ctx = llm_module.ChatContext().append(
        text="You are a helpful real-time voice assistant like Alexa. Reply in 1-2 short sentences maximum. Be direct.",
        role="system",
    )

    assistant = VoiceAssistant(
        vad=vad,
        stt=whisper_stt,
        llm=ollama_llm,
        tts=coqui_tts,
        chat_ctx=initial_ctx,
    )

    assistant.start(ctx.room)


# -----------------------
# Run Worker
# -----------------------
if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            api_key=LIVEKIT_API_KEY,
            api_secret=LIVEKIT_API_SECRET,
            ws_url=LIVEKIT_URL,
        )
    )