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
| Voice detection | "someone is speaking" / "silence" | Silero, runs locally |
| Speech-to-text | audio to words, while you speak | Deepgram |
| Turn detection | decides you have finished your thought | Smart Turn, runs locally |
| LLM | writes the reply | DeepSeek |
| Text-to-speech | reply to audio, sentence by sentence | Cartesia |

The whole pipeline is one list in [pipeline.py](pipeline.py). Read it top to bottom.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and API keys for Deepgram, DeepSeek and Cartesia.

```
cp .env.example .env     # then fill in the three keys
uv sync
uv run main.py
```

Open http://localhost:7860, allow the microphone, and talk.

## Layout

```
config.py     settings, read from the environment once
pipeline.py   the stages, in order
main.py       starts a conversation when a browser connects
```

## Rules this code follows

1. The pipeline is one literal list, in one place, in the order audio flows.
2. One file per job.
3. Settings are read once, in `config.py`. Nothing else touches the environment.
4. A custom stage needs a one-line reason: what the caller would hear without it.
5. Names say what things do.
6. No abstraction until a second real case exists.
