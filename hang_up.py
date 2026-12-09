"""The agent's way to end the call: the only code that hangs up from the agent's side.

Like the lookups, it is a plain async function the LLM can call; Pipecat reads its
name and docstring to describe it to the LLM.
"""

from pipecat.frames.frames import EndWorkerFrame, FunctionCallResultProperties, TTSSpeakFrame

GOODBYE = "Thanks for calling, goodbye!"


async def end_call(params):
    """End the phone call.

    Call this when the caller says they are done, for example "that's all", "thanks,
    bye" or "goodbye". Don't say goodbye yourself: this says it for you, then hangs up.
    """
    # Once this runs the call is ending, so the caller talking over the goodbye can't
    # be answered. Let it play to the end instead of cutting it off.
    goodbye = TTSSpeakFrame(GOODBYE)
    goodbye.interruptible = False
    await params.llm.push_frame(goodbye)

    # The LLM has nothing left to say, so don't ask it for another reply.
    await params.result_callback(
        {"status": "call ended"}, properties=FunctionCallResultProperties(run_llm=False)
    )

    # Sent the same way as the goodbye, so it reaches the end of the pipeline only after
    # the goodbye's audio, and the call ends once that has played.
    await params.llm.push_frame(EndWorkerFrame(reason="the caller said goodbye"))
