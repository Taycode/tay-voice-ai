"""If Flux's "the caller finished" is lost again, a one-word interruption never ends.

Replays a call from 12-07: the agent is talking, the caller says "Interest.", and Flux
sends the words and "the caller finished" back to back with no live words before them.
"""

import asyncio

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.turns.user_start import MinWordsUserTurnStartStrategy
from pipecat.turns.user_stop import EagerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from flux_stt import keep_turn_end


def caller_turn_closes(turn_end: ProposedUserStoppedSpeakingFrame) -> bool:
    # Opens the turn on the final words, as turn_start.py does when Flux sent no
    # live words, without loading the Tone model.
    user_turn, _ = LLMContextAggregatorPair(
        LLMContext(),
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                start=[MinWordsUserTurnStartStrategy(min_words=1)],
                stop=[EagerUserTurnStopStrategy()],
            )
        ),
    )
    down, _ = asyncio.run(
        run_test(
            user_turn,
            frames_to_send=[
                BotStartedSpeakingFrame(),
                ProposedUserStartedSpeakingFrame(),
                SleepFrame(0.1),
                TranscriptionFrame("Interest.", "", "", finalized=True),
                turn_end,
                SleepFrame(0.3),
            ],
        )
    )
    return any(isinstance(frame, UserStoppedSpeakingFrame) for frame in down)


def test_turn_closes_when_flux_turn_end_is_kept():
    assert caller_turn_closes(keep_turn_end(ProposedUserStoppedSpeakingFrame()))


def test_pipecat_still_loses_the_turn_end():
    # Fails once Pipecat fixes https://github.com/pipecat-ai/pipecat/issues/6156:
    # then delete flux_stt.py and this file.
    assert not caller_turn_closes(ProposedUserStoppedSpeakingFrame())
