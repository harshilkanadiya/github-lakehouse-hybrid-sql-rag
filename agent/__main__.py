"""Ask the agent from the command line:  python -m agent "which repo merges PRs fastest?"."""

from __future__ import annotations

import argparse
import json
import logging

from ingestion.config import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--json", action="store_true", help="print the full JSON response")
    args = parser.parse_args()
    setup_logging(logging.WARNING)

    from agent.service import build_agent

    response = build_agent().ask(args.question)
    if args.json:
        print(json.dumps(response.model_dump(mode="json"), indent=2))
        return
    print(f"\nroute: {response.route_used}   latency: {response.latency_ms} ms   {response.usage}")
    if response.sql_executed:
        print(f"\nSQL ({response.sql_retries} retries):\n{response.sql_executed}")
    elif response.sql_error:
        print(f"\nSQL failed: {response.sql_error}")
    print(f"\n{response.answer}")
    for c in response.citations:
        print(f'  [{c.source}] {c.url}\n      "{c.quote}"')
    if response.citations_dropped:
        print(f"  ({response.citations_dropped} unverifiable citation(s) removed)")


if __name__ == "__main__":
    main()
