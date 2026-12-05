"""List prices in USD per 1M tokens, used for the *estimated* cost shown in the observability drawer.
The free tiers cost nothing; the estimate shows what the same traffic would cost on a paid plan.
Prices change: update them here (they are display-only and never affect behaviour)."""

PRICES = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "openrouter/free": (0.0, 0.0),      # OpenRouter free router: the model behind it varies, so no paid estimate
}
DEFAULT_PRICE = (0.50, 1.50)


def estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    p_in, p_out = PRICES.get(model, DEFAULT_PRICE)
    return round((tokens_in * p_in + tokens_out * p_out) / 1_000_000, 6)
