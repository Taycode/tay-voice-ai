"""If Flux's "the caller finished" is lost again, a one-word interruption never ends.

Replays a call from 12-07: the agent is talking, the caller says "Interest.", and Flux
sends the words and "the caller finished" back to back with no live words before them.

If the caller's finish time is placed wrong, every reply time in the call summary is off.
"""

import asyncio
import time

import pytest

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
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.turns.user_start import MinWordsUserTurnStartStrategy
from pipecat.turns.user_stop import EagerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from flux_stt import FluxSTT, keep_turn_end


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
    # then delete flux_stt.py's first job, this test and the one above.
    assert not caller_turn_closes(ProposedUserStoppedSpeakingFrame())


class FakeWebsocket:
    async def send(self, audio: bytes):
        pass


def test_caller_finish_time_counts_from_the_current_connection(monkeypatch):
    # Flux EndOfTurn from 12-13: "What's the weather like in Lagos right now?",
    # last word "now?" ending 3.52 s into the 4.0 s of audio Flux had been sent.
    stt = FluxSTT(api_key="test")
    stt._sample_rate = 16000
    one_second = b"\x00" * 32000

    async def send_and_finish_turn() -> TranscriptionFrame:
        stt._websocket = FakeWebsocket()
        await stt._transport_send_audio(one_second)
        # A reconnect: Flux's clock starts again at 0.
        stt._websocket = FakeWebsocket()
        for _ in range(4):
            await stt._transport_send_audio(one_second)
        turn = {
            "event": "EndOfTurn",
            "audio_window_end": 4.0,
            "words": [{"word": "now?", "end": 3.52}],
        }
        frame = TranscriptionFrame(
            "What's the weather like in Lagos right now?", "", "", result=turn, finalized=True
        )
        await stt.push_frame(frame)
        return frame

    async def pass_on(self, frame, direction=None):
        pass

    monkeypatch.setattr(DeepgramFluxSTTService, "push_frame", pass_on)
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    frame = asyncio.run(send_and_finish_turn())
    assert frame.metadata["caller_finished_at"] == pytest.approx(1000.0 - 0.48)
