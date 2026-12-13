# tay-voice-ai

A personal project to learn how real-time voice AI works by building one: an agent that listens, takes turns, thinks and speaks. Browser first, a phone number later.

Built on [Pipecat](https://github.com/pipecat-ai/pipecat), using only its stock parts.

## What happens in one turn

```
your voice → speech-to-text → turn-taking → LLM → text-to-speech → its voice
```

| Stage | What it does | Provided by |
|---|---|---|
| Transport | carries audio in and out | Pipecat's local browser page, or a phone call through Twilio ([twilio_call.py](twilio_call.py)), or over SIP (Pipecat's SIP transport) |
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

## On the phone

Someone dials the Twilio number. Twilio answers and asks this process what to do; Pipecat's
runner replies "stream the call to our WebSocket". From then on Twilio sends the caller's
audio over that WebSocket (8 kHz mu-law, the phone network's format) and plays whatever
audio comes back. The pipeline is the same one the browser uses.

Twilio has to reach your laptop from the internet, which is what [ngrok](https://ngrok.com/)
is for: it gives you a public address that forwards to port 7860. The free plan gives you one
fixed domain, so you only set up Twilio once.

1. Start the tunnel: `ngrok http 7860`, and note your domain (like `something.ngrok-free.app`).
2. In the Twilio console: Phone Numbers > Manage > Active numbers > your number >
   Voice Configuration. Set "A call comes in" to Webhook, `https://<your-ngrok-domain>/`, HTTP POST.
3. Start the agent with your domain, without `https://`:

```
uv run main.py -t twilio -x <your-ngrok-domain>
```

Then dial the number. No Twilio keys are needed: when the call ends, the agent closes the
WebSocket and Twilio hangs up.

While ngrok runs, anyone who finds the address can start a conversation that spends your
Deepgram, DeepSeek and Cartesia credit. Stop ngrok when you're done testing.

The log shows Twilio's side of the call in lines that start with `Twilio:`:

| Log line | What it means |
|---|---|
| `call ... started, stream ...` | Twilio opened the WebSocket; the call is live |
| `first audio sent Ns after Twilio's stream started` | when the greeting started going out; the caller hears silence at least this long after pickup |
| `sent clear, the caller cut in` | the caller interrupted, so Twilio drops the reply audio it still held |
| `stream stopped, the caller hung up` | the caller ended the call |
| `closing the stream, which ends the call` | the agent ended the call |
| `played-up-to-here marks came back N ms after we sent them` | once per call: every second of reply audio we ask Twilio to tell us when it has played up to there. The time is a round trip: our audio's way to Twilio, its wait in Twilio's buffer, and the answer's way back. The phone network's delay to the caller's ear is not in it |

### Over SIP: the bot answers the call itself (works only with a public address)

Instead of Twilio answering and streaming, a Twilio Elastic SIP Trunk hands the raw call to
this process, and Pipecat's SIP transport (baresip inside) answers it like a desk phone:
SIP messages set the call up, and the voice travels as RTP packets straight between Twilio
and the bot.

```
uv run main.py -t sip -d    # one call per run; settings are the SIP_* lines in .env.example
```

**From a laptop it drops after 32 seconds.** We tried it with the trunk's address pointing at
an ngrok TCP tunnel to port 5060. Twilio's call (`INVITE`) arrived and the bot answered
(`200 OK`), but the answer says "write back to me at 192.168.x.x", the laptop's private
address. Twilio's confirmation (`ACK`) went there and was lost, the bot kept resending its
answer, and gave up at exactly 32 s. The caller hears silence throughout, because the
conversation only starts once the call is confirmed. baresip has no setting to put the
tunnel's address in that line.

On a host with a public address the answer carries that address, which is the setup
Pipecat's own SIP example uses with a Twilio trunk. We haven't run it that way.

## Layout

```
config.py     settings, read from the environment once
pipeline.py   the stages, in order
turn_start.py when the caller's speech counts as an interruption (asks Pipecat Tone)
flux_stt.py   Deepgram Flux, with one Pipecat bug worked around; stamps when you finished
main.py       starts a conversation when a browser connects or a call comes in
twilio_call.py the phone line: Twilio's WebSocket, with a log of what Twilio did
```

## Rules this code follows

1. The pipeline is one literal list, in one place, in the order audio flows.
2. One file per job.
3. Settings are read once, in `config.py`. Nothing else touches the environment.
4. A custom stage needs a one-line reason: what the caller would hear without it.
5. Names say what things do.
6. No abstraction until a second real case exists.
