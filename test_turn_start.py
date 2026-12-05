"""If a Flux spelling slips past the backchannel list, 'mhm' quietly interrupts again."""

import pytest

from turn_start import only_backchannels


@pytest.mark.parametrize("text", ["Okay.", "Mhm.", "yeah", "Uh-huh", "Mm-hmm."])
def test_backchannel_is_ignored(text):
    assert only_backchannels(text)


@pytest.mark.parametrize("text", ["No.", "Yeah, but wait", "okay so", "wait"])
def test_real_words_interrupt(text):
    assert not only_backchannels(text)
