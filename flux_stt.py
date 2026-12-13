"""Our Deepgram Flux wrapper, with two separate jobs.

1. Without it, a one-word interruption ends in "Sorry, I didn't catch that."

When the caller says a short word while the agent talks, Flux can send the words and
"the caller finished" back to back. Our turn start (turn_start.py) reads the words and
interrupts the agent, and Pipecat's interruption clears every message still waiting,
"the caller finished" included. The turn then never closes. Marking that message as
one an interruption must keep fixes it.

A Pipecat bug, open as https://github.com/pipecat-ai/pipecat/issues/6156.
Delete this job once a Pipecat release fixes it.

2. It stamps each finished turn with the wall-clock time the caller's last word ended,
so the call summary can time the reply from there.

Flux gives word times in seconds of the audio we sent it. So we keep a tally of how
much audio went out and when the latest piece left, and place the last word from that.
A new connection starts Flux's clock at 0 again, so the tally restarts with it.
"""

import time

from pipecat.frames.frames import Frame, ProposedUserStoppedSpeakingFrame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService


def keep_turn_end(frame: Frame) -> Frame:
    """Mark Flux's "the caller finished" so an interruption cannot clear it."""
    if isinstance(frame, ProposedUserStoppedSpeakingFrame):
        frame.interruptible = False
    return frame


def caller_finished_at(turn: dict, secs_sent: float, last_sent_at: float) -> float | None:
    """Wall-clock time the turn's last word ended, or None if Flux gave no word times."""
    words = turn.get("words")
    if not words or "end" not in words[-1]:
        return None
    # The last word ended this many seconds before the latest audio we sent.
    return last_sent_at - (secs_sent - words[-1]["end"])


class FluxSTT(DeepgramFluxSTTService):
    """Deepgram Flux, with its end-of-turn message kept and the caller's finish time stamped."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._tallied_websocket = None
        self._secs_sent = 0.0
        self._last_sent_at = 0.0

    async def _transport_send_audio(self, audio: bytes):
        # Every send goes through here, the watchdog's silence included.
        if self._websocket is not self._tallied_websocket:
            self._tallied_websocket = self._websocket
            self._secs_sent = 0.0
        await super()._transport_send_audio(audio)
        self._secs_sent += len(audio) / (self.sample_rate * 2)
        self._last_sent_at = time.time()

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        if isinstance(frame, TranscriptionFrame) and frame.finalized:
            finished_at = caller_finished_at(frame.result, self._secs_sent, self._last_sent_at)
            if finished_at is not None:
                frame.metadata["caller_finished_at"] = finished_at
        await super().push_frame(keep_turn_end(frame), direction)
