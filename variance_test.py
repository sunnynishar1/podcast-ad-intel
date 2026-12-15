"""Step 2: see temperature with your own eyes.

Same prompt, N runs at T=0 and N runs at T=1. Count distinct answers.

Run:
    python variance_test.py --provider gemini
    python variance_test.py --provider ollama --runs 5
"""
import argparse
from collections import Counter

from llm import PROVIDERS, get_client

# A prompt with several valid answers, so sampling has room to vary.
PROMPT = "Name one company that often sponsors podcasts. Reply with the company name only."


def run(client, model: str, temperature: float, runs: int) -> Counter:
    answers = Counter()
    for _ in range(runs):
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": PROMPT}],
            temperature=temperature,
        )
        text = (resp.choices[0].message.content or "").strip().rstrip(".")
        answers[text] += 1
    return answers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=PROVIDERS, default="gemini")
    ap.add_argument("--model", help="override the provider's default model")
    ap.add_argument("--runs", type=int, default=5)
    args = ap.parse_args()

    client, model = get_client(args.provider, args.model)
    print(f"provider: {args.provider} ({model}), runs per temperature: {args.runs}\n")

    for t in (0.0, 1.0):
        answers = run(client, model, t, args.runs)
        print(f"T={t}: {len(answers)} distinct answer(s)")
        for text, n in answers.most_common():
            print(f"   {n}x  {text}")
        print()


if __name__ == "__main__":
    main()
