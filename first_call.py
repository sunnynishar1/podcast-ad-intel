"""Step 1: one LLM call, and everything you should look at besides the text.

Run:
    python first_call.py --provider gemini
    python first_call.py --provider ollama
"""
import argparse
import time

from llm import PROVIDERS, cost_inr, get_client

DEFAULT_PROMPT = (
    "In two sentences, explain why podcast hosts read sponsor ads themselves "
    "instead of playing a pre-recorded commercial."
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=PROVIDERS, default="gemini")
    ap.add_argument("--model", help="override the provider's default model")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    args = ap.parse_args()

    client, model = get_client(args.provider, args.model)

    start = time.perf_counter()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": args.prompt}],
        temperature=0,
    )
    latency = time.perf_counter() - start

    choice = resp.choices[0]
    usage = resp.usage

    print(f"provider      : {args.provider} ({model})")
    print(f"reply         : {choice.message.content}")
    print(f"finish_reason : {choice.finish_reason}")
    print(f"prompt_tokens : {usage.prompt_tokens}")
    print(f"output_tokens : {usage.completion_tokens}")

    # Thinking models spend hidden "reasoning" tokens before answering.
    # They are billed as output tokens even though you never see them.
    details = getattr(usage, "completion_tokens_details", None)
    reasoning = getattr(details, "reasoning_tokens", None) if details else None
    if reasoning:
        print(f"  of which reasoning (hidden): {reasoning}")

    print(f"latency       : {latency:.2f}s")
    cost = cost_inr(args.provider, usage.prompt_tokens, usage.completion_tokens)
    if cost is None:
        print("paid-tier cost: n/a (fill prices in llm.py)")
    else:
        print(f"paid-tier cost: Rs {cost:.4f}")


if __name__ == "__main__":
    main()
