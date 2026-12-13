# tay-voice-ai

A personal project to learn how real-time voice AI works by building one: an agent that listens, takes turns, thinks and speaks. Browser first, a phone number later.

Built on [Pipecat](https://github.com/pipecat-ai/pipecat), using only its stock parts.

## What happens in one turn

```
your voice → speech-to-text → turn-taking → LLM → text-to-speech → its voice
```

| Stage | What it does | Provided by |
|---|---|---|
| Transport | carries audio in and out | Pipecat's local browser page |
| Speech-to-text | audio to words, while you speak | Deepgram Flux |
| Turn detection | decides when you start and finish your turn | Deepgram Flux, same service |
| Backchannels | while the agent talks, tells "mhm" from a real interruption | Pipecat Tone, a small model that runs locally |
| Voice detection | marks when you went quiet, for Pipecat's per-stage latency printout and as a second clock beside Flux's | Silero, runs locally |
| LLM | writes the reply | DeepSeek |
| Tools | weather, public holidays, exchange rates, web search, hang up | Open-Meteo, Nager.Date, Frankfurter, Keenable (all free, no key); [lookups.py](lookups.py), [hang_up.py](hang_up.py) |
| Text-to-speech | reply to audio, sentence by sentence; reports when each word plays | Cartesia |

The whole pipeline is one list in [pipeline.py](pipeline.py). Read it top to bottom.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and three API keys: Deepgram (speech-to-text),
DeepSeek (the LLM) and Cartesia (the voice).

```
cp .env.example .env     # then fill in the three keys
uv sync
uv run main.py
```

Open http://localhost:7860, allow the microphone, and talk.

Run the tests with `uv run pytest`.

## How reply time is measured

Each reply is timed from the moment your last word ended to the moment our server sends the agent's first audio. Flux reports when each word it heard ended, and it is the same service whose words the agent answers, so the clock can't start at an earlier pause ([call_latency.py](call_latency.py), [flux_stt.py](flux_stt.py)). Silero's "you went quiet" is printed beside it on every turn: it can miss quiet last words, and then its clock starts at the pause before them. Both clocks stop when our server sends the first audio, so the time for audio to cross the network and play on your side is not included.

## Layout

```
config.py     settings, read from the environment once
pipeline.py   the stages, in order
turn_start.py when the caller's speech counts as an interruption (asks Pipecat Tone)
flux_stt.py   Deepgram Flux, with one Pipecat bug worked around; stamps when you finished
main.py       starts a conversation when a browser connects
```

## Rules this code follows

1. The pipeline is one literal list, in one place, in the order audio flows.
2. One file per job.
3. Settings are read once, in `config.py`. Nothing else touches the environment.
4. A custom stage needs a one-line reason: what the caller would hear without it.
5. Names say what things do.
6. No abstraction until a second real case exists.
