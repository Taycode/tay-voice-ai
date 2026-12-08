"""Without it, a one-word interruption ends in "Sorry, I didn't catch that."

When the caller says a short word while the agent talks, Flux can send the words and
"the caller finished" back to back. Our turn start (turn_start.py) reads the words and
interrupts the agent, and Pipecat's interruption clears every message still waiting,
"the caller finished" included. The turn then never closes. Marking that message as
one an interruption must keep fixes it.

A Pipecat bug, open as https://github.com/pipecat-ai/pipecat/issues/6156.
Delete this file once a Pipecat release fixes it.
"""

from pipecat.frames.frames import Frame, ProposedUserStoppedSpeakingFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService


def keep_turn_end(frame: Frame) -> Frame:
    """Mark Flux's "the caller finished" so an interruption cannot clear it."""
    if isinstance(frame, ProposedUserStoppedSpeakingFrame):
        frame.interruptible = False
    return frame


class FluxSTT(DeepgramFluxSTTService):
    """Deepgram Flux, with its end-of-turn message kept through interruptions."""

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        await super().push_frame(keep_turn_end(frame), direction)
