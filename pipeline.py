"""The voice pipeline: every stage of one conversation turn, in the order audio flows.

Pipecat moves "frames" (audio chunks, transcripts, LLM text, control signals) from
one stage to the next. Reading the list in build_pipeline top to bottom is reading
what happens when the caller speaks.
"""

from dataclasses import dataclass
from datetime import date

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregator,
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepseek.llm import DeepSeekLLMService
from pipecat.services.keenable.search import KeenableWebSearch
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_stop import EagerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from config import Settings
from flux_stt import FluxSTT
from hang_up import end_call
from lookups import convert_currency, public_holidays, weather
from turn_start import IgnoreBackchannelsTurnStart


@dataclass
class VoicePipeline:
    pipeline: Pipeline
    context: LLMContext  # the conversation so far, as the LLM sees it
    assistant_turn: LLMAssistantAggregator  # records what the agent said


async def build_pipeline(transport: BaseTransport, settings: Settings) -> VoicePipeline:
    # Speech-to-text AND turn detection: Deepgram Flux streams words back while the caller
    # speaks, and also decides when their turn starts and ends. The end-of-turn message
    # carries the final words, so no transcript can arrive after the turn is over.
    # Flux also sends an early "probably done" (Pipecat's default confidence, 0.5) before
    # it is sure (end_of_turn_confidence). The LLM starts on that early signal; see below.
    # FluxSTT is Pipecat's Flux service with one bug worked around, and it stamps when
    # the caller's last word ended for the latency summary; see flux_stt.py.
    stt = FluxSTT(
        api_key=settings.deepgram_api_key,
        settings=FluxSTT.Settings(eot_threshold=settings.end_of_turn_confidence),
        enable_eager_end_of_turn=True,
    )

    # LLM: writes the reply, streamed word by word. Its instructions also carry today's
    # date (for "is Friday a holiday?") and how to open the call, so the conversation
    # itself holds only what was actually said.
    instructions = (
        f"{settings.system_prompt} Today is {date.today():%A, %d %B %Y}. "
        f"{settings.greeting_instruction}"
    )
    llm = DeepSeekLLMService(
        api_key=settings.deepseek_api_key,
        settings=DeepSeekLLMService.Settings(system_instruction=instructions),
    )

    # Text-to-speech: turns the reply into audio, one sentence at a time.
    # Cartesia reports when each word plays, so the reply's text is recorded word by word
    # as the caller hears it. When the caller cuts in, the agent remembers only the words
    # that were heard, not the rest of the reply.
    tts = CartesiaTTSService(
        api_key=settings.cartesia_api_key,
        settings=CartesiaTTSService.Settings(voice=settings.voice),
    )

    # The tools the LLM may call mid-reply. Pipecat reads each function's signature and
    # docstring to describe it to the LLM, and runs it when the LLM asks.
    # Web search is Pipecat's Keenable tool (free, no key): fetching its tools opens a
    # connection to Keenable's server, which Pipecat closes when the call ends.
    # Keenable also offers page fetching and billing; only the search is useful on a call.
    keenable = await KeenableWebSearch().tools()
    web_search = [tool for tool in keenable.standard_tools if tool.name == "search_web_pages"]
    context = LLMContext(tools=[weather, public_holidays, convert_currency, *web_search, end_call])

    # Turn-taking. Flux (above) decides; these two rules just act on what it says:
    #   start: Flux heard the caller begin a turn  -> open it (and interrupt the agent),
    #          unless the agent is talking and a small local model (Pipecat Tone) reads
    #          the caller's words, with the agent's, as only "mhm" or "okay"
    #   stop:  Flux thinks the caller has probably finished -> the LLM starts replying,
    #          but the reply is held until Flux is sure. If the caller keeps talking, or
    #          their final words differ, the held reply is thrown away and never heard.
    # Silero voice detection decides nothing here. It only marks the moment the caller
    # went quiet, for Pipecat's per-stage latency breakdown (main.py) and as the second
    # clock the call summary prints beside Flux's (call_latency.py).
    user_turn, assistant_turn = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(),
            user_turn_strategies=UserTurnStrategies(
                # assistant_turn is assigned on this same line; the rule reads it only
                # later, during the call, to see what the agent is saying.
                start=[IgnoreBackchannelsTurnStart(agent_words=lambda: assistant_turn.aggregation_string())],
                stop=[EagerUserTurnStopStrategy()],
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
    return VoicePipeline(pipeline=pipeline, context=context, assistant_turn=assistant_turn)
