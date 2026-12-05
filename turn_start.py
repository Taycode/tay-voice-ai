"""Without it, saying 'mhm' stops the agent mid-answer.

Deepgram Flux proposes "the caller started a turn" on any speech. While the agent is
talking, this rule holds that proposal until Flux's words show a real interruption:
a word that is not a backchannel ("mhm", "yeah", "okay"...). While the agent is quiet,
every proposal opens the turn at once, so "yeah" as an answer still counts.
"""

import re

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterimTranscriptionFrame,
    ProposedUserStartedSpeakingFrame,
    TranscriptionFrame,
)
from pipecat.turns.user_start import ExternalUserTurnStartStrategy

# Sounds a listener makes to say "go on". "no" and "yes" are left out on purpose:
# a one-word "No" must still stop the agent, and "yes" usually answers it.
# "uh huh" with a space is not covered: "huh" on its own often means "what?".
BACKCHANNELS = {
    "mhm", "mhmm", "mm", "mmm", "mm-hmm", "mm-hm", "hmm", "uh-huh",
    "uh", "um", "yeah", "yep", "ok", "okay", "right", "sure", "cool", "wow",
}

# A word is letters or digits, with hyphens or apostrophes allowed inside it,
# so "Mm-hmm." gives "mm-hmm" and "Yeah, but" gives "yeah" and "but".
WORD = re.compile(r"\w+(?:[-']\w+)*")


def only_backchannels(text: str) -> bool:
    """True if every word in text is a backchannel.

    Empty text (a cough Flux heard but could not put into words) counts as True:
    there is nothing in it that should stop the agent.
    """
    return all(word in BACKCHANNELS for word in WORD.findall(text.lower()))


class IgnoreBackchannelsTurnStart(ExternalUserTurnStartStrategy):
    """Opens the caller's turn on Flux's proposal, unless it is only a backchannel."""

    def __init__(self):
        super().__init__()
        self._bot_speaking = False
        self._held = False  # a proposal arrived while the agent was talking

    async def handle_user_turn_started(self):
        self._held = False

    async def process_frame(self, frame: Frame):
        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
        elif isinstance(frame, ProposedUserStartedSpeakingFrame):
            if self._bot_speaking:
                self._held = True
            else:
                await self.report_user_turn_started()
        elif isinstance(frame, (InterimTranscriptionFrame, TranscriptionFrame)) and self._held:
            # Flux's text is the whole turn so far, so one check covers "mhm, wait".
            if not only_backchannels(frame.text):
                await self.report_user_turn_started()
            elif isinstance(frame, TranscriptionFrame):
                # Flux ended a turn that was only "mhm": drop it, so it is not
                # glued onto the front of the caller's next real turn.
                logger.info(f"ignored backchannel: '{frame.text}'")
                await self.trigger_reset_aggregation()
                self._held = False
        else:
            # UserStartedSpeakingFrame: a turn announced elsewhere, adopted as is.
            await super().process_frame(frame)
