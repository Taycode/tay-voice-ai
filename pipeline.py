"""The voice pipeline: every stage of one conversation turn, in the order audio flows.

Pipecat moves "frames" (audio chunks, transcripts, LLM text, control signals) from
one stage to the next. Reading the list in build_pipeline top to bottom is reading
what happens when the caller speaks.
"""

from dataclasses import dataclass

from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.deepseek.llm import DeepSeekLLMService
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from config import Settings


@dataclass
class VoicePipeline:
    pipeline: Pipeline
    context: LLMContext  # the conversation so far, as the LLM sees it


def build_pipeline(transport: BaseTransport, settings: Settings) -> VoicePipeline:
    # Speech-to-text: streams the caller's audio out, gets words back while they speak.
    stt = DeepgramSTTService(api_key=settings.deepgram_api_key)

    # LLM: writes the reply, streamed word by word.
    llm = DeepSeekLLMService(
        api_key=settings.deepseek_api_key,
        settings=DeepSeekLLMService.Settings(system_instruction=settings.system_prompt),
    )

    # Text-to-speech: turns the reply into audio, one sentence at a time.
    tts = CartesiaTTSService(
        api_key=settings.cartesia_api_key,
        settings=CartesiaTTSService.Settings(voice=settings.cartesia_voice_id),
    )

    # Turn-taking. Two questions are answered here, by two small local models:
    #   "is someone speaking right now?"  -> Silero voice activity detection (VAD)
    #   "have they finished their thought?" -> Smart Turn, which listens to how the
    #                                          last words sounded, not just to silence
    context = LLMContext()
    user_turn, assistant_turn = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(),
            user_turn_strategies=UserTurnStrategies(
                stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=LocalSmartTurnAnalyzerV3())],
            ),
        ),
    )

    pipeline = Pipeline(
        [
            transport.input(),  # caller's audio in
            stt,  # audio -> words
            user_turn,  # waits until the caller's turn is over, then hands the words on
            llm,  # words -> reply text
            tts,  # reply text -> audio
            transport.output(),  # agent's audio out
            assistant_turn,  # records what the agent said, so the next turn has context
        ]
    )
    return VoicePipeline(pipeline=pipeline, context=context)
