"""Run the agent locally, and talk to it in the browser or on the phone.

    uv run main.py                              # browser
    uv run main.py -t twilio -x <ngrok domain>  # phone, through Twilio (twilio_call.py)

In the browser, open the address it prints. Pipecat's development runner serves a small
web page that sends your microphone to this process and plays the reply. On the phone,
dial the Twilio number; the README says how to point it here.
"""

from loguru import logger
from pipecat.frames.frames import LLMRunFrame
from pipecat.observers.loggers.transcription_log_observer import TranscriptionLogObserver
from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_response_universal import AssistantTurnStoppedMessage
from pipecat.runner.types import RunnerArguments, WebSocketRunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.transports.base_transport import TransportParams
from pipecat.workers.runner import WorkerRunner

from call_latency import CallLatencySummary
from config import load_settings
from pipeline import build_pipeline
from twilio_call import twilio_transport

# How each kind of connection carries audio; the runner's -t flag picks one. A Twilio
# call is not listed: twilio_call.py builds its transport itself.
TRANSPORTS = {
    "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
}


async def bot(runner_args: RunnerArguments):
    """One conversation. The runner calls this each time a browser connects or a call comes in."""
    settings = load_settings()
    # Started with -t twilio, the only WebSocket that reaches us is Twilio streaming a call.
    if isinstance(runner_args, WebSocketRunnerArguments):
        transport = await twilio_transport(runner_args.websocket)
    else:
        transport = await create_transport(runner_args, TRANSPORTS)
    voice = await build_pipeline(transport, settings)

    # A stopwatch beside the pipeline: from the caller going quiet to the agent's
    # first audio, split by stage. enable_metrics makes each service report its share.
    latency = UserBotLatencyObserver()
    summary = CallLatencySummary()  # the same numbers, summed up when the call ends
    worker = PipelineWorker(
        voice.pipeline,
        params=PipelineParams(enable_metrics=True),
        observers=[latency, summary, TranscriptionLogObserver()],  # also log what the caller said
    )
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    @latency.event_handler("on_latency_measured")
    async def count_reply(observer, secs):
        summary.add_reply(secs)

    @latency.event_handler("on_latency_breakdown")
    async def print_latency(observer, breakdown):
        logger.info("Turn latency:\n" + "\n".join(breakdown.turn_contribution_lines()))
        summary.add_turn(breakdown)

    @voice.assistant_turn.event_handler("on_assistant_turn_stopped")
    async def log_what_was_heard(aggregator, message: AssistantTurnStoppedMessage):
        """When the caller cuts the agent off, show what it will remember of that reply."""
        if message.interrupted:
            kept = f'"{message.content}"' if message.content else "nothing"
            logger.info(f"Cut off. Agent remembers: {kept}")

    @transport.event_handler("on_client_connected")
    async def greet(transport, client):
        # The caller has not said anything yet. Run the LLM on its instructions alone,
        # which tell it how to open the call. Every transport reports "connected"; a phone
        # never sends the browser page's "client ready", so greeting on that was silent.
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def hang_up(transport, client):
        logger.info("Caller left, ending the conversation")
        await runner.cancel()

    await runner.run()
    # Here, not in the caller-left handler above: when the agent ends the call, the caller
    # never "leaves", so only this line runs for both endings.
    summary.log()


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
