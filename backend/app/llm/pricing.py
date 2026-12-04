"""List prices in USD per 1M tokens, used for the *estimated* cost shown in the observability drawer.
The free tiers cost nothing; the estimate shows what the same traffic would cost on a paid plan.
Prices change: update them here (they are display-only and never affect behaviour)."""

PRICES = {
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
}
DEFAULT_PRICE = (0.50, 1.50)


def estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    p_in, p_out = PRICES.get(model, DEFAULT_PRICE)
    return round((tokens_in * p_in + tokens_out * p_out) / 1_000_000, 6)
