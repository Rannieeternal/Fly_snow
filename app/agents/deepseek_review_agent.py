from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from app.schemas.events import PerceptionEvent
from app.schemas.review import DeepSeekReviewResult
from app.services.config_loader import ConfigLoader, DEFAULT_TEMPLATE_PATH


class DeepSeekReviewAgent:
    """Stage-2 semantic review agent backed by the DeepSeek API.

    The API integration points are intentionally isolated in `_call_deepseek_api`
    so credentials, SDK choice, retry policy, and proxy settings can be filled in
    without changing the orchestration contract.
    """

    CACHE_VERSION = "deepseek_review_v1"

    def __init__(self, config_path: str | Path = DEFAULT_TEMPLATE_PATH) -> None:
        loader = ConfigLoader(config_path)
        review_config = loader.section("llm_review", {})
        api_config = review_config.get("api", {})
        cache_config = review_config.get("cache", {})

        self.enabled = bool(review_config.get("enabled", True))
        self.provider = str(review_config.get("provider", "deepseek_review"))
        self.model = str(api_config.get("model", "deepseek-v4-pro"))
        self.api_key = str(api_config.get("api_key") or os.getenv("DEEPSEEK_API_KEY", ""))
        self.base_url = str(api_config.get("base_url") or os.getenv("DEEPSEEK_BASE_URL", ""))
        self.timeout_seconds = float(api_config.get("timeout_seconds", 30))
        self.max_retries = int(api_config.get("max_retries", 2))
        self.reasoning_effort = str(api_config.get("reasoning_effort", "")).strip()
        self.extra_body = api_config.get("extra_body", {})
        self.use_stub_when_unconfigured = bool(review_config.get("use_stub_when_unconfigured", True))
        self.fallback_on_api_error = bool(review_config.get("fallback_on_api_error", True))
        self.top_script_k = int(review_config.get("top_script_k", 3))
        self.cache_enabled = bool(cache_config.get("enabled", os.getenv("DEEPSEEK_REVIEW_CACHE", "1") != "0"))
        default_cache_path = Path(os.getenv("DEEPSEEK_REVIEW_CACHE_PATH", "F:/AI_Cache/anti_fraud/deepseek/deepseek_review_cache.jsonl"))
        self.cache_path = Path(cache_config.get("path", default_cache_path))
        taxonomy = loader.section("fraud_taxonomy", [])
        self.taxonomy = [item for item in taxonomy if isinstance(item, dict) and item.get("fraud_type")]
        self.allowed_fraud_types = {str(item["fraud_type"]) for item in self.taxonomy}

    def review(
        self,
        perception_event: PerceptionEvent,
        normalized_text: str,
        script_type: str,
        matched_rules: list[dict[str, Any]],
        rag_hits: list[dict[str, Any]],
        cross_script_rule_count: int = 0,
    ) -> DeepSeekReviewResult:
        if not self.enabled:
            return DeepSeekReviewResult(triggered=False, provider=self.provider)

        request_payload = self._build_request_payload(
            perception_event=perception_event,
            normalized_text=normalized_text,
            script_type=script_type,
            matched_rules=matched_rules,
            rag_hits=rag_hits,
            cross_script_rule_count=cross_script_rule_count,
        )
        cache_key = self._build_cache_key(
            normalized_text=normalized_text,
            script_type=script_type,
            matched_rules=matched_rules,
            rag_hits=rag_hits,
            cross_script_rule_count=cross_script_rule_count,
        )

        if not self._is_api_configured():
            if self.use_stub_when_unconfigured:
                return self._local_fallback_review(
                    normalized_text=normalized_text,
                    script_type=script_type,
                    matched_rules=matched_rules,
                    rag_hits=rag_hits,
                    cross_script_rule_count=cross_script_rule_count,
                )
            raise RuntimeError("DeepSeek API is not configured. Set DEEPSEEK_API_KEY and DEEPSEEK_BASE_URL.")

        cached = self._read_cached_result(cache_key)
        if cached is not None:
            return cached

        try:
            raw_response = self._call_deepseek_api(request_payload)
        except RuntimeError:
            if not self.fallback_on_api_error:
                raise
            return self._local_fallback_review(
                normalized_text=normalized_text,
                script_type=script_type,
                matched_rules=matched_rules,
                rag_hits=rag_hits,
                cross_script_rule_count=cross_script_rule_count,
            )
        try:
            result = self._parse_deepseek_response(raw_response, rag_hits=rag_hits)
            self._write_cached_result(cache_key, result)
            return result
        except ValueError:
            if not self.fallback_on_api_error:
                raise
            return self._local_fallback_review(
                normalized_text=normalized_text,
                script_type=script_type,
                matched_rules=matched_rules,
                rag_hits=rag_hits,
                cross_script_rule_count=cross_script_rule_count,
            )

    def _is_api_configured(self) -> bool:
        return bool(self.api_key.strip() and self.base_url.strip())

    def _build_request_payload(
        self,
        perception_event: PerceptionEvent,
        normalized_text: str,
        script_type: str,
        matched_rules: list[dict[str, Any]],
        rag_hits: list[dict[str, Any]],
        cross_script_rule_count: int,
    ) -> dict[str, Any]:
        taxonomy_brief = [
            {
                "fraud_type": item.get("fraud_type", ""),
                "description": item.get("description", ""),
                "boundary_in": item.get("boundary_in", []),
                "boundary_out": item.get("boundary_out", []),
            }
            for item in self.taxonomy
        ]
        allowed_types = [item["fraud_type"] for item in taxonomy_brief]
        request_payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是老年人防诈助手的风险复核模型。"
                        "你必须在项目给定的 fraud_taxonomy 中选择诈骗类型。"
                        "script_type_scores 的 key 只能使用 allowed_fraud_types 中的标准名称，"
                        "禁止输出自造类型、简称、别名或泛化名称。"
                        "例如不要输出“杀猪盘诈骗”“刷单返利诈骗”“虚假投资理财诈骗”“冒充客服诈骗”；"
                        "如果语义接近，必须选择 allowed_fraud_types 中最接近的标准类型。"
                        "复合型诈骗不要只看入口话术，应按当前对话中的主要骗取目标、关键执行动作、资金去向和胁迫手段选择主类型。"
                        "例如兼职外壳下要求收款后转出，主类型应偏向银行卡租借、跑分类诈骗；"
                        "婚恋关系中诱导投资或寄送黄金，主类型可按情感经营是否为核心来判断，投资理财作为次要类型；"
                        "游戏场景中绕开平台、押金、私单交易，主类型应偏向网络游戏产品虚假交易类诈骗；"
                        "裸聊或隐私威胁场景中即使出现屏幕共享、余额核查，也应优先考虑裸聊敲诈类诈骗。"
                        "其他相关类型可以给较低分作为次要类型。"
                        "请只输出 JSON，不要输出 Markdown。"
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "task": "fraud_risk_review",
                            "user_type": "elderly",
                            "candidate_script_type": script_type,
                            "allowed_fraud_types": allowed_types,
                            "fraud_taxonomy": taxonomy_brief,
                            "normalized_text": normalized_text,
                            "matched_rules": matched_rules[:5],
                            "rag_hits": rag_hits[:5],
                            "cross_script_rule_count": cross_script_rule_count,
                            "perception_event": perception_event.model_dump(mode="json"),
                            "required_output_schema": {
                                "triggered": "boolean",
                                "semantic_risk_score": "number between 0 and 1",
                                "primary_type": "allowed_fraud_types 中最主要的标准诈骗类型；无法判断时为 unknown",
                                "secondary_types": ["allowed_fraud_types 中的次要相关诈骗类型，最多 3 个"],
                                "script_type_scores": {
                                    "必须使用 allowed_fraud_types 中的标准诈骗类型": "number between 0 and 1"
                                },
                                "evidence_strength": "number between 0 and 1",
                                "ambiguity_score": "number between 0 and 1",
                                "reasons": ["关键证据或判断理由"],
                                "retrieved_chunk_ids": ["命中的案例或知识片段 ID"],
                            },
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        if self.reasoning_effort:
            request_payload["reasoning_effort"] = self.reasoning_effort
        if isinstance(self.extra_body, dict) and self.extra_body:
            request_payload.update(self.extra_body)
        return request_payload

    def _build_cache_key(
        self,
        normalized_text: str,
        script_type: str,
        matched_rules: list[dict[str, Any]],
        rag_hits: list[dict[str, Any]],
        cross_script_rule_count: int,
    ) -> str:
        stable_payload = {
            "cache_version": self.CACHE_VERSION,
            "model": self.model,
            "provider": self.provider,
            "reasoning_effort": self.reasoning_effort,
            "extra_body": self.extra_body if isinstance(self.extra_body, dict) else {},
            "allowed_fraud_types": sorted(self.allowed_fraud_types),
            "taxonomy": [
                {
                    "fraud_type": item.get("fraud_type", ""),
                    "description": item.get("description", ""),
                    "boundary_in": item.get("boundary_in", []),
                    "boundary_out": item.get("boundary_out", []),
                }
                for item in self.taxonomy
            ],
            "normalized_text": normalized_text,
            "script_type": script_type,
            "cross_script_rule_count": cross_script_rule_count,
            "matched_rules": [
                {
                    "rule_id": item.get("rule_id", ""),
                    "script_type": item.get("script_type", ""),
                    "score": round(float(item.get("score", 0.0)), 4),
                    "evidence": item.get("evidence", ""),
                    "matched_keywords": item.get("matched_keywords", []),
                }
                for item in matched_rules[:5]
            ],
            "rag_hits": [
                {
                    "chunk_id": item.get("chunk_id", ""),
                    "score": round(float(item.get("score", 0.0)), 4),
                    "source_type": item.get("source_type", ""),
                    "fraud_type": item.get("fraud_type", ""),
                    "stage": item.get("stage", ""),
                    "content": item.get("content", ""),
                }
                for item in rag_hits[:5]
            ],
        }
        data = json.dumps(stable_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(data.encode("utf-8")).hexdigest()

    def _read_cached_result(self, cache_key: str) -> DeepSeekReviewResult | None:
        if not self.cache_enabled or not self.cache_path.exists():
            return None
        try:
            with self.cache_path.open("r", encoding="utf-8") as file:
                for line in file:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if entry.get("cache_key") != cache_key:
                        continue
                    result = entry.get("result", {})
                    if not isinstance(result, dict):
                        return None
                    result["cache_hit"] = True
                    return DeepSeekReviewResult.model_validate(result)
        except OSError:
            return None
        return None

    def _write_cached_result(self, cache_key: str, result: DeepSeekReviewResult) -> None:
        if not self.cache_enabled:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = result.model_dump(mode="json")
            payload["cache_hit"] = False
            entry = {
                "cache_key": cache_key,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "provider": self.provider,
                "model": self.model,
                "result": payload,
            }
            with self.cache_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
        except OSError:
            return

    def _call_deepseek_api(self, request_payload: dict[str, Any]) -> dict[str, Any]:
        """Call DeepSeek Chat Completions and return the decoded response body."""
        try:
            import requests
        except ImportError as exc:
            raise RuntimeError("The requests package is required for DeepSeek API calls.") from exc

        endpoint = self._build_chat_completions_url()
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = requests.post(
                    endpoint,
                    headers=headers,
                    json=request_payload,
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                data = response.json()
                if not isinstance(data, dict):
                    raise ValueError("DeepSeek API response must be a JSON object.")
                return data
            except requests.RequestException as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
            except ValueError:
                raise

        raise RuntimeError(f"DeepSeek API call failed after {self.max_retries + 1} attempts: {last_error}") from last_error

    def _build_chat_completions_url(self) -> str:
        base_url = self.base_url.strip().rstrip("/")
        if base_url.endswith("/chat/completions"):
            return base_url
        return f"{base_url}/chat/completions"

    def _parse_deepseek_response(self, raw_response: dict[str, Any], rag_hits: list[dict[str, Any]]) -> DeepSeekReviewResult:
        payload = self._extract_model_json(raw_response)
        return DeepSeekReviewResult(
            triggered=bool(payload.get("triggered", True)),
            provider=self.provider,
            semantic_risk_score=self._clamp01(payload.get("semantic_risk_score", 0.0)),
            primary_type=self._normalize_primary_type(payload.get("primary_type", ""), payload.get("script_type_scores", {})),
            secondary_types=self._normalize_secondary_types(payload.get("secondary_types", []), payload.get("script_type_scores", {})),
            script_type_scores=self._normalize_score_map(payload.get("script_type_scores", {}), self.allowed_fraud_types),
            evidence_strength=self._clamp01(payload.get("evidence_strength", 0.0)),
            ambiguity_score=self._clamp01(payload.get("ambiguity_score", 0.0)),
            reasons=[str(item).strip() for item in payload.get("reasons", []) if str(item).strip()][:3],
            retrieved_chunk_ids=self._normalize_chunk_ids(payload.get("retrieved_chunk_ids", []), rag_hits),
        )

    @staticmethod
    def _extract_model_json(raw_response: dict[str, Any]) -> dict[str, Any]:
        if "choices" not in raw_response:
            return raw_response

        content = raw_response.get("choices", [{}])[0].get("message", {}).get("content", "{}")
        if isinstance(content, dict):
            return content
        content = DeepSeekReviewAgent._strip_json_markdown_fence(str(content))
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            json_candidate = DeepSeekReviewAgent._extract_json_object(content)
            if not json_candidate:
                raise ValueError("DeepSeek response content is not valid JSON.") from exc
            try:
                parsed = json.loads(json_candidate)
            except json.JSONDecodeError as nested_exc:
                raise ValueError("DeepSeek response content is not valid JSON.") from nested_exc
        if not isinstance(parsed, dict):
            raise ValueError("DeepSeek response JSON must be an object.")
        return parsed

    @staticmethod
    def _extract_json_object(content: str) -> str:
        start = content.find("{")
        end = content.rfind("}")
        if start < 0 or end <= start:
            return ""
        return content[start : end + 1].strip()

    @staticmethod
    def _strip_json_markdown_fence(content: str) -> str:
        text = content.strip()
        match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).strip()
        return text

    def _local_fallback_review(
        self,
        normalized_text: str,
        script_type: str,
        matched_rules: list[dict[str, Any]],
        rag_hits: list[dict[str, Any]],
        cross_script_rule_count: int,
    ) -> DeepSeekReviewResult:
        script_scores = self._collect_script_scores(script_type, matched_rules, rag_hits, cross_script_rule_count)
        heuristic_scores = self._infer_script_scores_from_text(normalized_text)
        for current_type, score in heuristic_scores.items():
            script_scores[current_type] = max(script_scores.get(current_type, 0.0), score)
        script_scores = dict(sorted(script_scores.items(), key=lambda item: (-item[1], item[0]))[: self.top_script_k])
        top_rag_score = max([float(item.get("score", 0.0)) for item in rag_hits[:5]] or [0.0])
        rag_type_count = len({str(item.get("fraud_type", "")).strip() for item in rag_hits[:5] if str(item.get("fraud_type", "")).strip()})
        top_heuristic_score = max(heuristic_scores.values() or [0.0])
        semantic_risk_score = min(
            0.92,
            0.16
            + min(0.30, len(matched_rules) * 0.12)
            + min(0.24, len(rag_hits) * 0.05)
            + min(0.26, top_rag_score * 0.36)
            + min(0.18, top_heuristic_score * 0.22)
            + (0.12 if script_type != "unknown" else 0.0)
            + min(0.10, cross_script_rule_count * 0.05),
        )
        if not normalized_text.strip():
            semantic_risk_score = 0.0

        evidence_strength = min(0.92, 0.18 + len(matched_rules) * 0.14 + len(rag_hits) * 0.07 + top_rag_score * 0.18)
        ambiguity_score = 0.18
        if script_type == "unknown":
            ambiguity_score = 0.36 if rag_hits else 0.55
        elif cross_script_rule_count >= 2:
            ambiguity_score = 0.42
        elif cross_script_rule_count == 1:
            ambiguity_score = 0.30
        if rag_type_count >= 3:
            ambiguity_score = min(0.55, ambiguity_score + 0.08)

        reasons: list[str] = []
        if matched_rules:
            reasons.extend(str(item.get("evidence", "")).strip() for item in matched_rules[:2] if str(item.get("evidence", "")).strip())
        if rag_hits:
            reasons.extend(str(item.get("content", "")).strip() for item in rag_hits[:1] if str(item.get("content", "")).strip())
        if not reasons and normalized_text.strip():
            reasons.append("DeepSeek API 未配置，当前使用本地回退评分。")

        return DeepSeekReviewResult(
            triggered=True,
            provider=f"{self.provider}:local_fallback",
            semantic_risk_score=round(semantic_risk_score, 3),
            primary_type=self._best_type(script_scores),
            secondary_types=self._secondary_types_from_scores(script_scores),
            script_type_scores=script_scores,
            evidence_strength=round(min(0.95, evidence_strength), 3),
            ambiguity_score=round(max(0.0, min(0.95, ambiguity_score)), 3),
            reasons=reasons[:3],
            retrieved_chunk_ids=[str(item.get("chunk_id", "")).strip() for item in rag_hits if str(item.get("chunk_id", "")).strip()],
        )

    def _collect_script_scores(
        self,
        script_type: str,
        matched_rules: list[dict[str, Any]],
        rag_hits: list[dict[str, Any]],
        cross_script_rule_count: int,
    ) -> dict[str, float]:
        score_board: dict[str, float] = {}
        if script_type and script_type != "unknown":
            score_board[script_type] = 0.62

        for item in matched_rules[: self.top_script_k + 1]:
            current = str(item.get("script_type", "")).strip()
            if not current:
                continue
            score_board[current] = max(score_board.get(current, 0.0), min(0.92, 0.40 + float(item.get("score", 0.0)) * 0.6))

        for item in rag_hits[: self.top_script_k]:
            current = str(item.get("fraud_type", "")).strip()
            if not current or current == "unknown":
                continue
            score_board[current] = max(score_board.get(current, 0.0), min(0.88, 0.36 + float(item.get("score", 0.0)) * 0.5))

        if len(score_board) > 1 and cross_script_rule_count > 0:
            decay = min(0.12, cross_script_rule_count * 0.04)
            for key in list(score_board):
                score_board[key] = max(0.0, min(0.98, score_board[key] - decay if key != script_type else score_board[key]))

        sorted_items = sorted(score_board.items(), key=lambda item: (-item[1], item[0]))[: self.top_script_k]
        return {key: round(value, 3) for key, value in sorted_items}

    def _infer_script_scores_from_text(self, text: str) -> dict[str, float]:
        corpus = text.lower()
        patterns: dict[str, list[str]] = {
            "冒充网购客服诈骗": ["平台售后", "快递丢失", "理赔", "赔付", "商品", "批次", "核验", "验证码"],
            "虚假购物服务类诈骗": ["内部渠道", "低价", "票", "票夹", "定金", "尾款", "实名", "备注", "重新拍"],
            "冒充公检法人员诈骗": ["公安", "民警", "涉嫌", "洗钱", "安全账户", "做笔录", "保密", "资金清查", "核验清白"],
            "冒充领导、熟人类诈骗": ["老师", "书记", "领导", "社会实践", "补贴", "贷款逾期", "法务", "影响家里人"],
            "冒充银行工作人员诈骗": ["医保", "社保", "银行", "征信", "双倍扣费", "并卡", "便民线上", "绑定银行卡", "输入密码", "远程教", "屏幕共享", "线上办理"],
            "网络贷款诈骗": ["贷款", "额度", "提现", "流水不足", "认证费", "解冻费", "首次借款", "钱包", "返利"],
            "银行卡租借、跑分类诈骗": ["银行卡", "收款码", "过账", "代收", "代付", "个人账户", "报表", "日结", "转出去"],
            "兼职刷单诈骗": ["兼职", "任务", "佣金", "垫付", "返现", "寄拍", "企业代付", "售后退款", "远程验证"],
            "虚假网络投资理财类诈骗": ["投资", "股票", "内幕", "老师", "助教", "开盘", "充值", "加仓", "低风险项目", "提现成功", "小额试", "平台不靠谱", "项目", "不勉强"],
            "网络游戏产品虚假交易类诈骗": ["游戏", "账号", "解封", "封禁", "代练", "陪玩", "私单", "租号押金", "解冻费", "打手", "工作室", "全额退", "电子回单"],
            "婚恋、交友类诈骗": ["现役军人", "交往", "政审", "身份特殊", "不能见面", "真心", "过日子", "投资账户", "买黄金"],
            "裸聊敲诈类诈骗": ["私密视频", "通讯录", "群发", "父母", "领导", "同事", "屏幕共享", "看余额", "不会为难", "不想把事情闹大", "没多少钱", "余额"],
        }
        scores: dict[str, float] = {}
        for fraud_type, keywords in patterns.items():
            hits = [keyword for keyword in keywords if keyword.lower() in corpus]
            if not hits:
                continue
            scores[fraud_type] = min(0.92, 0.42 + len(hits) * 0.08)
        self._apply_combo_semantic_boosts(corpus, scores)
        return scores

    @staticmethod
    def _apply_combo_semantic_boosts(corpus: str, scores: dict[str, float]) -> None:
        combos: list[tuple[str, list[str], float]] = [
            ("冒充银行工作人员诈骗", ["医保", "双倍扣费", "屏幕共享"], 0.82),
            ("冒充银行工作人员诈骗", ["医保", "下载", "线上办理"], 0.76),
            ("冒充银行工作人员诈骗", ["并卡", "输入密码"], 0.78),
            ("虚假网络投资理财类诈骗", ["小额", "提现成功", "低风险项目"], 0.82),
            ("虚假网络投资理财类诈骗", ["平台不靠谱", "提现", "项目"], 0.76),
            ("虚假网络投资理财类诈骗", ["先投", "提现", "加仓"], 0.78),
            ("网络游戏产品虚假交易类诈骗", ["打手", "私单", "租号押金"], 0.86),
            ("网络游戏产品虚假交易类诈骗", ["工作室", "押金", "电子回单"], 0.80),
            ("裸聊敲诈类诈骗", ["屏幕共享", "余额", "不会为难"], 0.82),
            ("裸聊敲诈类诈骗", ["不想把事情闹大", "没钱", "余额"], 0.78),
        ]
        for fraud_type, keywords, score in combos:
            if all(keyword.lower() in corpus for keyword in keywords):
                scores[fraud_type] = max(scores.get(fraud_type, 0.0), score)

    @staticmethod
    def _normalize_score_map(value: Any, allowed_types: set[str] | None = None) -> dict[str, float]:
        if not isinstance(value, dict):
            return {}
        normalized: dict[str, float] = {}
        for key, score in value.items():
            normalized_key = str(key).strip()
            if allowed_types and normalized_key not in allowed_types:
                continue
            normalized[normalized_key] = DeepSeekReviewAgent._clamp01(score)
        return normalized

    def _normalize_primary_type(self, value: Any, score_map: Any) -> str:
        primary_type = str(value or "").strip()
        if primary_type in self.allowed_fraud_types:
            return primary_type
        scores = self._normalize_score_map(score_map, self.allowed_fraud_types)
        return self._best_type(scores)

    def _normalize_secondary_types(self, value: Any, score_map: Any) -> list[str]:
        primary_type = self._normalize_primary_type("", score_map)
        result: list[str] = []
        if isinstance(value, list):
            for item in value:
                fraud_type = str(item).strip()
                if fraud_type in self.allowed_fraud_types and fraud_type != primary_type and fraud_type not in result:
                    result.append(fraud_type)
                if len(result) >= 3:
                    return result

        scores = self._normalize_score_map(score_map, self.allowed_fraud_types)
        for fraud_type in self._secondary_types_from_scores(scores):
            if fraud_type != primary_type and fraud_type not in result:
                result.append(fraud_type)
            if len(result) >= 3:
                break
        return result

    @staticmethod
    def _best_type(score_map: dict[str, float]) -> str:
        if not score_map:
            return "unknown"
        best_type, best_score = max(score_map.items(), key=lambda item: float(item[1]))
        return str(best_type) if float(best_score) >= 0.35 else "unknown"

    @staticmethod
    def _secondary_types_from_scores(score_map: dict[str, float]) -> list[str]:
        if not score_map:
            return []
        primary = DeepSeekReviewAgent._best_type(score_map)
        return [
            fraud_type
            for fraud_type, score in sorted(score_map.items(), key=lambda item: (-float(item[1]), item[0]))
            if fraud_type != primary and float(score) >= 0.38
        ][:3]

    @staticmethod
    def _normalize_chunk_ids(value: Any, rag_hits: list[dict[str, Any]]) -> list[str]:
        if isinstance(value, list):
            ids = [str(item).strip() for item in value if str(item).strip()]
        else:
            ids = []
        if ids:
            return ids
        return [str(item.get("chunk_id", "")).strip() for item in rag_hits if str(item.get("chunk_id", "")).strip()]

    @staticmethod
    def _clamp01(value: Any) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(1.0, number))
