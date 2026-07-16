from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.orchestrator_agent import OrchestratorAgent
from app.agents.rule_engine import RuleEngine
from app.schemas.events import PerceptionEvent


DEFAULT_TEXT = "老师带单，有内幕消息，保本高收益，现在账户冻结了，需要补保证金才能提现，再追加资金就能解冻。"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a fake-investment fraud test case through the rule engine and orchestrator.")
    parser.add_argument("--text", default=DEFAULT_TEXT, help="Input text to evaluate.")
    parser.add_argument("--money", default="5000元", help="Money entity attached to the test event.")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    engine = RuleEngine()
    matches = engine.match(args.text)

    event = PerceptionEvent(
        session_id="invest_case_001",
        sources=["chat_text"],
        chat_text=args.text,
        entities={"money": [args.money]},
    )

    agent = OrchestratorAgent()
    decision = agent.run(event)

    output = {
        "input_text": args.text,
        "rule_matches": [
            {
                "rule_id": item["rule_id"],
                "script_type": item["script_type"],
                "matched_keywords": item["matched_keywords"],
                "score": item["score"],
            }
            for item in matches
        ],
        "decision": decision.model_dump(),
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
