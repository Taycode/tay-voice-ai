"""Settings for the agent, read from the environment once at startup.

Nothing else in the project reads the environment. If a setting matters, it is a
field here, so there is one place to see everything that can be configured.
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

SYSTEM_PROMPT = (
    "You are a friendly travel helper on a voice call, answering travel questions. "
    "For current facts such as the weather, public holidays or exchange rates, use your tools "
    "instead of guessing. "
    "For anything else current that you don't know, search the web. "
    "Before using a tool, say in a few words what you're checking, naming it, for example "
    "'Checking the weather in Lagos', so the caller can correct you if you misheard. Then call "
    "the tool in the same reply. Never say you'll check something and then stop without "
    "calling the tool. "
    "You hear the caller through a phone line and a speech-to-text service, so their words "
    "can reach you wrong. If a request sounds garbled or doesn't make sense, ask them to say "
    "it again instead of guessing or looking up something odd. "
    "When the caller is finished, call end_call. Don't say goodbye yourself; it does that. "
    "Your words are spoken aloud, so use plain sentences: no lists, no emojis, no markup. "
    "Say numbers the way a person would say them out loud. "
    "Keep each reply to one or two short sentences."
)

GREETING_INSTRUCTION = (
    "When the call starts, greet the caller in one short sentence and ask how you can help."
)

# Cartesia's stock English voice "Tessa - Kind Companion": warm and conversational.
# Any Cartesia voice ID works; set CARTESIA_VOICE in .env to change it.
DEFAULT_VOICE = "6ccbfb76-1fc6-48f7-b71d-91ac6298247b"

# How sure Deepgram Flux must be that the caller has finished before the agent answers,
# 0.5 to 0.9. Higher waits through more mid-sentence pauses but answers later. Flux's own
# default is 0.7; start stricter and tune it by ear.
END_OF_TURN_CONFIDENCE = 0.85


@dataclass(frozen=True)
class Settings:
    deepgram_api_key: str  # speech-to-text
    deepseek_api_key: str  # LLM
    cartesia_api_key: str  # text-to-speech
    voice: str
    end_of_turn_confidence: float
    system_prompt: str
    greeting_instruction: str


def load_settings() -> Settings:
    """Read .env and the environment. Fail with a clear message if a key is missing."""
    load_dotenv()
    return Settings(
        deepgram_api_key=_required("DEEPGRAM_API_KEY"),
        deepseek_api_key=_required("DEEPSEEK_API_KEY"),
        cartesia_api_key=_required("CARTESIA_API_KEY"),
        voice=os.getenv("CARTESIA_VOICE", DEFAULT_VOICE),
        end_of_turn_confidence=END_OF_TURN_CONFIDENCE,
        system_prompt=SYSTEM_PROMPT,
        greeting_instruction=GREETING_INSTRUCTION,
    )


def _required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise SystemExit(f"Missing {name}. Copy .env.example to .env and fill it in.")
    return value
