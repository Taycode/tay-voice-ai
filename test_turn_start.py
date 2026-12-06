"""Real Flux transcripts from our calls must land on the right side of the threshold.

If a model update starts reading "Okay." as an interruption, "mhm" stops the agent
again; if it reads "No." as a nod, the caller can't stop it. Downloads the model the
first time it runs.
"""

import pytest
from pipecat.classifiers.tone.model import PipecatToneReaderModel

from turn_start import BACKCHANNEL_CONFIDENCE

AGENT = "Paris is known for its art, food, and landmarks like the Eiffel Tower and the Louvre."


@pytest.fixture(scope="module")
def backchannel():
    # The model the rule's classifier loads, called directly so no event loop is needed.
    model = PipecatToneReaderModel.download()
    return lambda text: model.tag(text, AGENT)["backchannel"]["probability"]


@pytest.mark.parametrize("text", ["Okay.", "k.", "Mhm.", "Uh-huh.", "Yeah."])
def test_backchannel_is_ignored(backchannel, text):
    assert backchannel(text) >= BACKCHANNEL_CONFIDENCE


@pytest.mark.parametrize("text", ["No.", "Oh, wait.", "No. Wait.", "Tell me about", "Yeah, but"])
def test_real_words_interrupt(backchannel, text):
    assert backchannel(text) < BACKCHANNEL_CONFIDENCE
