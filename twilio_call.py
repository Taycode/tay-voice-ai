"""The phone line: someone dials our Twilio number and Twilio streams the call to us.

Twilio answers the call and asks Pipecat's runner what to do. The runner replies
"stream this call to wss://<your ngrok domain>/ws", so Twilio opens a WebSocket to this
process. Over it, Twilio sends the caller's audio (8 kHz mu-law, the phone network's
format) and plays whatever audio we send back. Pipecat's stock transport and Twilio
serializer do all of that; this file adds a log of what Twilio did, so a call can be
traced afterwards, and measures how far the caller's ear trails our server.

Ending the call needs no Twilio account keys: closing the WebSocket ends the stream, and
with nothing left for Twilio to do, it hangs up.
"""

import json
import time
from statistics import median

from fastapi import WebSocket
from loguru import logger
from pipecat.frames.frames import AudioRawFrame, CancelFrame, EndFrame, Frame, InterruptionFrame
from pipecat.runner.utils import parse_telephony_websocket
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport

# How often to ask Twilio "tell me when you have played up to here", in seconds of
# audio sent. The time until Twilio's answer reaches us is a round trip: our audio's way
# to Twilio, its wait in Twilio's playback buffer, and the answer's way back.
MARK_EVERY_SECS = 1.0


async def twilio_transport(websocket: WebSocket) -> FastAPIWebsocketTransport:
    """The transport for one phone call, from the WebSocket Twilio opened to us."""
    # Twilio's first messages say which call and which stream this is.
    _, call = await parse_telephony_websocket(websocket)
    logger.info(f"Twilio: call {call.call_id} started, stream {call.stream_id}")
    return FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=False,
            serializer=TracedTwilioSerializer(websocket, call.stream_id),
        ),
    )


class TracedTwilioSerializer(TwilioFrameSerializer):
    """Pipecat's Twilio serializer, plus a log line for each thing Twilio does.

    Without it, the log shows nothing of Twilio's side: the stock serializer drops
    Twilio's "mark" and "stop" messages, and Pipecat never sends a mark.
    """

    def __init__(self, websocket: WebSocket, stream_sid: str):
        # auto_hang_up off: we end the call by closing the WebSocket, not with Twilio's
        # REST API, so no Twilio keys are needed.
        super().__init__(stream_sid, params=TwilioFrameSerializer.InputParams(auto_hang_up=False))
        self._websocket = websocket
        self._started_at = time.monotonic()
        self._first_audio_logged = False
        self._audio_since_mark_secs = 0.0
        self._marks_count = 0
        self._marks_sent: dict[str, float] = {}  # mark name -> when we sent it
        self._playback_delays: list[float] = []
        self._summary_logged = False

    async def serialize(self, frame: Frame) -> str | bytes | None:
        if isinstance(frame, AudioRawFrame):
            await self._on_audio_out(frame)
        elif isinstance(frame, InterruptionFrame):
            # Twilio drops the audio it still holds. It also echoes every mark not yet
            # played right away, so those must not count as played.
            logger.info("Twilio: sent clear, the caller cut in")
            self._marks_sent.clear()
        elif isinstance(frame, (EndFrame, CancelFrame)):
            logger.info("Twilio: closing the stream, which ends the call")
            self._log_summary()
        return await super().serialize(frame)

    async def deserialize(self, data: str | bytes) -> Frame | None:
        message = json.loads(data)
        event = message.get("event")
        if event == "mark":
            self._on_mark_played(message["mark"]["name"])
        elif event == "stop":
            logger.info("Twilio: stream stopped, the caller hung up")
            self._log_summary()
        elif event != "media":
            logger.info(f"Twilio: {event}")
        return await super().deserialize(data)

    async def _on_audio_out(self, frame: AudioRawFrame):
        if not self._first_audio_logged:
            self._first_audio_logged = True
            secs = time.monotonic() - self._started_at
            logger.info(f"Twilio: first audio sent {secs:.2f}s after Twilio's stream started")

        self._audio_since_mark_secs += len(frame.audio) / (frame.sample_rate * 2)
        if self._audio_since_mark_secs >= MARK_EVERY_SECS:
            self._audio_since_mark_secs = 0.0
            # The transport sends one message per frame and the audio goes out after
            # this returns, so the mark is sent here directly. It marks every chunk
            # sent before this one.
            self._marks_count += 1
            name = str(self._marks_count)
            self._marks_sent[name] = time.monotonic()
            mark = {"event": "mark", "streamSid": self._stream_sid, "mark": {"name": name}}
            await self._websocket.send_text(json.dumps(mark))

    def _on_mark_played(self, name: str):
        sent_at = self._marks_sent.pop(name, None)
        if sent_at is None:
            return  # cleared by an interruption, never played
        delay = time.monotonic() - sent_at
        self._playback_delays.append(delay)
        logger.debug(f"Twilio: mark {name} came back {delay * 1000:.0f} ms after we sent it")

    def _log_summary(self):
        if self._summary_logged or not self._playback_delays:
            return
        self._summary_logged = True
        delays_ms = [delay * 1000 for delay in self._playback_delays]
        logger.info(
            f"Twilio: played-up-to-here marks came back {median(delays_ms):.0f} ms after we sent "
            f"them (median of {len(delays_ms)}, worst {max(delays_ms):.0f} ms)"
        )
