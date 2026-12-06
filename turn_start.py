"""Without it, saying 'mhm' stops the agent mid-answer.

Deepgram Flux proposes "the caller started a turn" on any speech. While the agent is
talking, this rule holds that proposal and asks a small local model, Pipecat Tone,
whether the caller's words are only a listening sound ("mhm", "okay") or a real
interruption. Tone reads the words together with what the agent is saying, so it
copes with spellings like "k." and needs no list of words to maintain.

While the agent is quiet, every proposal opens the turn at once, so "yeah" as an
answer still counts. And if the agent finishes speaking while the caller's words are
still held, the caller was answering the end of the reply, so that counts as a real turn.
"""

from collections.abc import Callable

from loguru import logger
from pipecat.classifiers.tone.classifier import PipecatToneClassifier
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterimTranscriptionFrame,
    ProposedUserStartedSpeakingFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.turns.user_start import ExternalUserTurnStartStrategy

# Tone's probability that the words are only a listening sound. At 0.5 or above the
# agent keeps talking. Checked on our call logs: "Okay." scores 0.92-1.00, "k." 0.83,
# real interruptions ("No.", "Oh, wait.", "Tell me about") 0.00-0.03.
BACKCHANNEL_CONFIDENCE = 0.5


class IgnoreBackchannelsTurnStart(ExternalUserTurnStartStrategy):
    """Opens the caller's turn on Flux's proposal, unless it is only a backchannel."""

    def __init__(self, agent_words: Callable[[], str]):
        """agent_words returns what the agent is saying right now, read with the caller's words."""
        super().__init__()
        self._agent_words = agent_words
        self._tone = PipecatToneClassifier()
        self._bot_speaking = False
        self._held = False  # a proposal arrived while the agent was talking

    async def setup(self, setup: FrameProcessorSetup):
        await super().setup(setup)
        # Loads the model once per process; the first run ever downloads it (~10 s).
        await self._tone.setup(setup.task_manager)

    async def cleanup(self):
        await self._tone.cleanup()
        await super().cleanup()

    async def handle_user_turn_started(self):
        self._held = False

    async def process_frame(self, frame: Frame):
        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            if self._held:
                # Still undecided when the agent finished: the caller was answering it.
                await self.report_user_turn_started()
        elif isinstance(frame, ProposedUserStartedSpeakingFrame):
            if self._bot_speaking:
                self._held = True
            else:
                await self.report_user_turn_started()
        elif isinstance(frame, (InterimTranscriptionFrame, TranscriptionFrame)) and self._held:
            # Flux's text is the whole turn so far, so one check covers "mhm, wait".
            text = frame.text.strip()
            if not text:
                # A cough Flux heard but could not put into words: nothing to act on.
                is_backchannel, probability = True, None
            else:
                probability = await self._backchannel_probability(text)
                is_backchannel = probability >= BACKCHANNEL_CONFIDENCE
            if not is_backchannel:
                logger.info(f"interruption: '{text}' (backchannel {probability:.2f})")
                await self.report_user_turn_started()
            elif isinstance(frame, TranscriptionFrame):
                # Flux ended a turn that was only "mhm": drop it, so it is not
                # glued onto the front of the caller's next real turn.
                score = "no words" if probability is None else f"{probability:.2f}"
                logger.info(f"ignored backchannel: '{text}' ({score})")
                await self.trigger_reset_aggregation()
                self._held = False
        else:
            # UserStartedSpeakingFrame: a turn announced elsewhere, adopted as is.
            await super().process_frame(frame)

    async def _backchannel_probability(self, text: str) -> float:
        """How likely the caller's words are only a listening sound, 0 to 1."""
        state = {"user": text, "assistant": self._agent_words() or None}
        results = await self._tone.ask(state, {"backchannel": self._tone.questions["backchannel"]})
        return results["backchannel"].probability
