from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.orchestrator_agent import OrchestratorAgent
from app.schemas.events import PerceptionEvent


def main() -> None:
    event = PerceptionEvent(
        session_id="s_20260404_001",
        sources=["chat_text", "asr_text", "ocr_text"],
        chat_text="客服说要验证码才能取消扣费",
        asr_text="你现在立刻把验证码报给我",
        ocr_text="自动续费 即将扣款 立即处理",
        visual_tags=["payment_ui", "customer_service_chat"],
        entities={"money": ["299元"], "sensitive": ["验证码"]},
        risk_hints=["催促", "索要验证码", "冒充客服"],
    )

    agent = OrchestratorAgent()
    decision = agent.run(event)
    print(decision.model_dump_json(indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
