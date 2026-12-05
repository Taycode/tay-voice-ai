"""One latency summary per call, so two runs can be compared with a single glance.

Pipecat's stopwatch reports each turn on its own. This collects those reports and,
when the call ends, prints the median and worst reply time, how much of it was spent
waiting for Flux to decide the caller had finished, and how many early replies were
started on Flux's "probably done" signal and how many of those were thrown away.
"""

from statistics import median

from loguru import logger
from pipecat.frames.frames import EagerTranscriptionFrame, UserTurnResponseCancelFrame
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.observers.user_bot_latency_observer import LatencyBreakdown, MeasuredFrom
from pipecat.processors.frame_processor import FrameDirection


class CallLatencySummary(BaseObserver):
    def __init__(self):
        super().__init__()
        self._reply_secs: list[float] = []  # caller went quiet -> agent's first audio
        self._waiting_secs: list[float] = []  # caller went quiet -> turn judged over
        # An observer sees a frame at every hop through the pipeline, so count ids.
        self._early_replies: set[int] = set()
        self._thrown_away: set[int] = set()

    def add_turn(self, breakdown: LatencyBreakdown):
        # The greeting is timed from the browser connecting, not from the caller.
        if breakdown.measured_from != MeasuredFrom.USER_SILENCE:
            return
        self._reply_secs.append(breakdown.total_secs)
        if breakdown.user_turn_secs is not None:
            self._waiting_secs.append(breakdown.user_turn_secs)

    async def on_push_frame(self, data: FramePushed):
        if data.direction != FrameDirection.DOWNSTREAM:
            return
        if isinstance(data.frame, EagerTranscriptionFrame):
            self._early_replies.add(data.frame.id)
        elif isinstance(data.frame, UserTurnResponseCancelFrame):
            self._thrown_away.add(data.frame.id)

    def log(self):
        if not self._reply_secs:
            logger.info("Call latency: no caller turns measured")
            return
        lines = [
            f"turns measured            {len(self._reply_secs)}",
            f"reply time                median {median(self._reply_secs):.2f}s, "
            f"worst {max(self._reply_secs):.2f}s",
        ]
        if self._waiting_secs:
            lines.append(
                f"  of which turn decision  median {median(self._waiting_secs):.2f}s, "
                f"worst {max(self._waiting_secs):.2f}s"
            )
        lines.append(
            f"early replies started     {len(self._early_replies)}, "
            f"thrown away {len(self._thrown_away)}"
        )
        logger.info("Call latency:\n" + "\n".join(lines))
