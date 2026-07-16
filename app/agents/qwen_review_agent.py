from __future__ import annotations

from app.agents.deepseek_review_agent import DeepSeekReviewAgent


# Backward-compatible alias. New code should import DeepSeekReviewAgent from
# app.agents.deepseek_review_agent.
QwenReviewAgent = DeepSeekReviewAgent
