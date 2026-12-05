"""Settings for the agent, read from the environment once at startup.

Nothing else in the project reads the environment. If a setting matters, it is a
field here, so there is one place to see everything that can be configured.
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

SYSTEM_PROMPT = (
    "You are a friendly assistant on a voice call. "
    "Your words are spoken aloud, so use plain sentences: no lists, no emojis, no markup. "
    "Keep each reply to one or two short sentences."
)

GREETING_INSTRUCTION = "Greet the caller in one short sentence and ask how you can help."

# One of Deepgram's stock English voices. Any voice name from their library works.
DEFAULT_VOICE = "aura-2-helena-en"


@dataclass(frozen=True)
class Settings:
    deepgram_api_key: str  # speech-to-text and text-to-speech
    deepseek_api_key: str  # LLM
    voice: str
    system_prompt: str
    greeting_instruction: str


def load_settings() -> Settings:
    """Read .env and the environment. Fail with a clear message if a key is missing."""
    load_dotenv()
    return Settings(
        deepgram_api_key=_required("DEEPGRAM_API_KEY"),
        deepseek_api_key=_required("DEEPSEEK_API_KEY"),
        voice=os.getenv("DEEPGRAM_VOICE", DEFAULT_VOICE),
        system_prompt=SYSTEM_PROMPT,
        greeting_instruction=GREETING_INSTRUCTION,
    )


def _required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise SystemExit(f"Missing {name}. Copy .env.example to .env and fill it in.")
    return value
