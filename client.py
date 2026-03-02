import asyncio
import os
import numpy as np
import sounddevice as sd
from dotenv import load_dotenv

from livekit import rtc
from livekit.api import AccessToken, VideoGrants

load_dotenv()

LIVEKIT_URL = os.getenv("LIVEKIT_URL", "ws://localhost:7880")
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY", "devkey")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET", "secret")
ROOM_NAME = "voice-room"

SAMPLE_RATE = 48000
NUM_CHANNELS = 1
FRAME_DURATION_MS = 20  # 20ms frames
SAMPLES_PER_FRAME = int(SAMPLE_RATE * FRAME_DURATION_MS / 1000)


async def main():
    token = (
        AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity("user1")
        .with_name("Voice User")
        .with_grants(VideoGrants(
            room_join=True,
            room=ROOM_NAME,
        ))
        .to_jwt()
    )

    room = rtc.Room()

    await room.connect(LIVEKIT_URL, token)
    print(f"Joined room: {ROOM_NAME}")

    # Create an AudioSource and publish it as a track
    audio_source = rtc.AudioSource(SAMPLE_RATE, NUM_CHANNELS)
    track = rtc.LocalAudioTrack.create_audio_track("microphone", audio_source)
    await room.local_participant.publish_track(track)
    print("Mic streaming... (press Ctrl+C to stop)")

    # Stream microphone audio into the track
    loop = asyncio.get_event_loop()

    async def capture_and_send():
        while True:
            # Record one frame of audio in a thread
            audio_data = await loop.run_in_executor(
                None,
                lambda: sd.rec(
                    SAMPLES_PER_FRAME,
                    samplerate=SAMPLE_RATE,
                    channels=NUM_CHANNELS,
                    dtype="int16",
                    blocking=True,
                ),
            )
            audio_bytes = audio_data.tobytes()
            frame = rtc.AudioFrame(
                data=audio_bytes,
                sample_rate=SAMPLE_RATE,
                num_channels=NUM_CHANNELS,
                samples_per_channel=SAMPLES_PER_FRAME,
            )
            await audio_source.capture_frame(frame)

    await capture_and_send()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nDisconnected.")