"""The agent's lookups: live facts the LLM can ask for in the middle of a reply.

Each tool is a plain async function. Pipecat reads its name, arguments and docstring
to tell the LLM what the tool does, so the docstrings below are written for the LLM.
Each one asks one free, keyless web service and hands back a small dict, or
{"error": ...} when the service can't answer, so the agent can say so out loud.
"""

import aiohttp

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HOLIDAYS_URL = "https://date.nager.at/api/v3/PublicHolidays/{year}/{country_code}"
EXCHANGE_URL = "https://api.frankfurter.dev/v1/latest"

# Each request gets this long. The caller is waiting on the line, so a slow service
# is reported as unavailable rather than waited for.
REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=4)

# Open-Meteo reports the sky as a WMO weather code; these are the words we speak.
SKY = {
    0: "clear",
    1: "mostly clear",
    2: "partly cloudy",
    3: "cloudy",
    45: "foggy",
    48: "foggy",
    51: "light drizzle",
    53: "drizzle",
    55: "heavy drizzle",
    56: "freezing drizzle",
    57: "freezing drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    66: "freezing rain",
    67: "freezing rain",
    71: "light snow",
    73: "snow",
    75: "heavy snow",
    77: "snow",
    80: "rain showers",
    81: "rain showers",
    82: "heavy rain showers",
    85: "snow showers",
    86: "heavy snow showers",
    95: "thunderstorms",
    96: "thunderstorms with hail",
    99: "thunderstorms with hail",
}


class LookupFailed(Exception):
    """A service couldn't answer. The message is what the LLM is told."""


async def weather(params, city: str):
    """Get the current weather in a city: temperature in Celsius and the sky.

    Use this whenever the caller asks about the weather now, or what to wear or pack
    for today. Never guess the weather.

    Args:
        city: The city's name, in English, e.g. "Lagos" or "Paris".
    """
    try:
        found = await _get_json(GEOCODING_URL, {"name": city, "count": 1})
        if not found.get("results"):
            raise LookupFailed(f"No city called {city} was found.")
        place = found["results"][0]
        forecast = await _get_json(
            FORECAST_URL,
            {
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,weather_code",
            },
        )
        now = forecast["current"]
        result = {
            "place": f"{place['name']}, {place.get('country', '')}".rstrip(", "),
            "temp_c": round(now["temperature_2m"]),
            "sky": SKY.get(now["weather_code"], "unknown"),
        }
    except LookupFailed as failure:
        result = {"error": str(failure)}
    await params.result_callback(result)


async def public_holidays(params, country_code: str, year: int):
    """List a country's public holidays for a year: each holiday's date and name.

    Use this when the caller asks whether a day is a public holiday somewhere, or when
    the holidays in a country are. Never guess holiday dates.

    Args:
        country_code: The country's two-letter ISO code, e.g. "NG" for Nigeria or "DE" for Germany.
        year: The year, e.g. 2026.
    """
    try:
        url = HOLIDAYS_URL.format(year=year, country_code=country_code.upper())
        holidays = await _get_json(url)
        result = {
            "country_code": country_code.upper(),
            "year": year,
            "holidays": [{"date": day["date"], "name": day["name"]} for day in holidays],
        }
    except LookupFailed as failure:
        result = {"error": str(failure)}
    await params.result_callback(result)


async def convert_currency(params, amount: float, from_currency: str, to_currency: str):
    """Convert an amount of money between two currencies at today's exchange rate.

    Use this when the caller asks how much something is worth in another currency, or
    what the exchange rate is. Never guess exchange rates. Rates come from the European
    Central Bank, which covers about 30 major currencies.

    Args:
        amount: How much money to convert, e.g. 100.
        from_currency: The three-letter currency code to convert from, e.g. "EUR".
        to_currency: The three-letter currency code to convert to, e.g. "USD".
    """
    source, target = from_currency.upper(), to_currency.upper()
    try:
        rates = await _get_json(EXCHANGE_URL, {"from": source, "to": target})
        rate = rates["rates"][target]
        result = {
            "amount": amount,
            "from": source,
            "to": target,
            "converted": round(amount * rate, 2),
            "rate": rate,
            "rate_date": rates["date"],
        }
    except LookupFailed as failure:
        result = {"error": str(failure)}
    await params.result_callback(result)


async def _get_json(url: str, query: dict | None = None):
    """GET a JSON answer. Any network failure, timeout or error status is a LookupFailed."""
    try:
        async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
            async with session.get(url, params=query) as response:
                if response.status != 200:
                    raise LookupFailed(f"The service couldn't answer that (status {response.status}).")
                return await response.json()
    except TimeoutError as failure:
        raise LookupFailed("The service didn't respond in time.") from failure
    except aiohttp.ClientError as failure:
        raise LookupFailed("The service couldn't be reached.") from failure
