"""One latency summary per call, so two runs can be compared with a single glance.

Each reply is timed from the moment the caller's last word ended to the agent's first
audio. Flux stamps that moment on its final transcript (see flux_stt.py), from the same
words the agent answers. Silero's "caller went quiet" is timed beside it on every turn,
because it misses quiet last words and then starts the clock at an earlier pause.

When the call ends, this prints the median, P95 and worst reply time, how much of it
was spent waiting for Flux to decide the caller had finished, how often Silero's clock
was off, and how many early replies were started on Flux's "probably done" signal and
how many of those were thrown away.
"""

import time
from statistics import median, quantiles

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    EagerTranscriptionFrame,
    TranscriptionFrame,
    UserStoppedSpeakingFrame,
    UserTurnResponseCancelFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection

# Further apart than this, Silero's clock counts as off for the turn.
SILERO_OFF_SECS = 0.3


class CallLatencySummary(BaseObserver):
    def __init__(self):
        super().__init__()
        self._reply_secs: list[float] = []  # caller's last word -> agent's first audio
        self._waiting_secs: list[float] = []  # caller's last word -> turn judged over
        self._silero_turns = 0  # turns where Silero heard the caller go quiet
        self._silero_off = 0  # ... and its clock was off by more than SILERO_OFF_SECS
        # An observer sees a frame at every hop through the pipeline, so count ids.
        self._early_replies: set[int] = set()
        self._thrown_away: set[int] = set()

        # The turn waiting for a reply. Cleared when the agent starts speaking.
        self._caller_turn = False
        self._last_word: str | None = None
        self._finished_at: float | None = None  # Flux: the caller's last word ended
        self._silero_quiet_at: float | None = None  # Silero: the caller went quiet
        self._turn_released_id: int | None = None
        self._turn_released_at: float | None = None

    async def on_push_frame(self, data: FramePushed):
        if data.direction != FrameDirection.DOWNSTREAM:
            return
        frame = data.frame
        if isinstance(frame, EagerTranscriptionFrame):
            self._early_replies.add(frame.id)
        elif isinstance(frame, UserTurnResponseCancelFrame):
            self._thrown_away.add(frame.id)
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            self._silero_quiet_at = None
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            # Silero waits stop_secs of silence before it says so; Pipecat's rule.
            self._silero_quiet_at = frame.timestamp - frame.stop_secs
        elif isinstance(frame, TranscriptionFrame):
            words = (frame.result or {}).get("words")
            self._caller_turn = True
            self._last_word = words[-1]["word"] if words else None
            self._finished_at = frame.metadata.get("caller_finished_at")
        elif isinstance(frame, UserStoppedSpeakingFrame):
            if frame.id != self._turn_released_id:  # first hop only
                self._turn_released_id = frame.id
                self._turn_released_at = time.time()
        elif isinstance(frame, BotStartedSpeakingFrame) and self._caller_turn:
            self._time_reply(time.time())

    def _time_reply(self, first_audio_at: float):
        """Count one reply, log its line, and clear the turn so later hops skip it."""
        if self._finished_at is None:
            logger.info("Reply not timed: Flux gave no word times")
        else:
            reply = first_audio_at - self._finished_at
            self._reply_secs.append(reply)
            if self._turn_released_at is not None:
                self._waiting_secs.append(self._turn_released_at - self._finished_at)
            silero = "none"
            if self._silero_quiet_at is not None:
                silero_reply = first_audio_at - self._silero_quiet_at
                silero = f"{silero_reply:.2f}s"
                self._silero_turns += 1
                if abs(silero_reply - reply) > SILERO_OFF_SECS:
                    self._silero_off += 1
            logger.info(
                f'Reply {reply:.2f}s after the caller\'s last word "{self._last_word}" '
                f"(Silero's clock: {silero})"
            )
        self._caller_turn = False
        self._finished_at = None
        self._silero_quiet_at = None
        self._turn_released_at = None

    def log(self):
        if not self._reply_secs:
            logger.info("Call latency: no caller turns measured")
            return
        lines = [
            f"turns measured            {len(self._reply_secs)}",
            f"reply time                median {median(self._reply_secs):.2f}s, "
            f"worst {max(self._reply_secs):.2f}s",
        ]
        # 95% of replies came faster than this. On one short call it is close to the worst;
        # it means more across many calls.
        if len(self._reply_secs) >= 2:
            p95 = quantiles(self._reply_secs, n=20, method="inclusive")[18]
            lines.append(f"  P95                     {p95:.2f}s")
        if self._waiting_secs:
            lines.append(
                f"  of which turn decision  median {median(self._waiting_secs):.2f}s, "
                f"worst {max(self._waiting_secs):.2f}s"
            )
        lines.append(
            f"Silero's clock off by >{SILERO_OFF_SECS}s  "
            f"{self._silero_off} of {self._silero_turns} turns"
        )
        lines.append(
            f"early replies started     {len(self._early_replies)}, "
            f"thrown away {len(self._thrown_away)}"
        )
        logger.info("Call latency, timed from the caller's last word:\n" + "\n".join(lines))
