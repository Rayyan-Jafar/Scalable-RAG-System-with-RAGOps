import asyncio

import httpx
import pytest

from conftest import service_module
from ragcommon.schemas import ABSTAIN_MESSAGE, RetrievedChunk

prompts = service_module("generation", "prompts")
llm_mod = service_module("generation", "llm")


def _chunk(i, text="Theft is covered when there is forcible entry."):
    return RetrievedChunk(id=str(i), score=0.8, doc_id="home", source="Home.pdf", title="Home Insurance",
                          page=i, section="Theft", text=text)


def test_prompt_contains_numbered_passages_and_rules():
    msgs = prompts.build_messages("Is theft covered?", [_chunk(1), _chunk(2)])
    assert msgs[0]["role"] == "system" and prompts.ABSTAIN_TOKEN in msgs[0]["content"]
    assert "[1] Home Insurance | p. 1 | section: Theft" in msgs[1]["content"]
    assert "<passage>" in msgs[1]["content"]


@pytest.mark.parametrize("raw,abstained,cited", [
    ("INSUFFICIENT_CONTEXT", True, []),
    ("insufficient_context.", True, []),
    ("", True, []),
    ("Yes, theft is covered [1], subject to forcible entry [2][9].", False, [1, 2]),
])
def test_parse_answer(raw, abstained, cited):
    answer, a, c = prompts.parse_answer(raw, n_contexts=3)
    assert a is abstained and c == cited
    if abstained:
        assert answer == ABSTAIN_MESSAGE


def _llm(handler, **kw):
    return llm_mod.OpenAICompatibleLLM(base_url="http://llm.test/v1", api_key="sk-test-1234567890abcdef",
                                       model="m", provider="test", price_in_per_mtok=1.0, price_out_per_mtok=2.0,
                                       backoff_base_s=0.01, transport=httpx.MockTransport(handler), **kw)


OK = {"choices": [{"message": {"content": "Covered [1]"}}], "usage": {"prompt_tokens": 1000, "completion_tokens": 500}}


def test_llm_retries_rate_limit_then_succeeds():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, json={"error": {"message": "slow down"}}, headers={"retry-after": "0"})
        return httpx.Response(200, json=OK)

    res = asyncio.run(_llm(handler, max_retries=2).chat([{"role": "user", "content": "q"}]))
    assert res.attempts == 3 and res.text == "Covered [1]"
    assert res.cost_usd == pytest.approx((1000 * 1.0 + 500 * 2.0) / 1e6)


def test_llm_does_not_retry_auth_errors():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(401, json={"error": {"message": "invalid key"}})

    with pytest.raises(llm_mod.LLMError) as err:
        asyncio.run(_llm(handler).chat([{"role": "user", "content": "q"}]))
    assert err.value.reason == "auth" and calls["n"] == 1


def test_llm_bounded_retries_then_fails():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(503, json={"error": {"message": "down"}})

    with pytest.raises(llm_mod.LLMError) as err:
        asyncio.run(_llm(handler, max_retries=2).chat([{"role": "user", "content": "q"}]))
    assert calls["n"] == 3 and err.value.reason == "server_error"


def test_circuit_breaker_opens_and_fails_fast():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        raise httpx.ConnectError("refused")

    client = _llm(handler, max_retries=0, breaker_threshold=2, breaker_cooldown_s=60)
    for _ in range(2):
        with pytest.raises(llm_mod.LLMError):
            asyncio.run(client.chat([{"role": "user", "content": "q"}]))
    before = calls["n"]
    with pytest.raises(llm_mod.LLMError) as err:
        asyncio.run(client.chat([{"role": "user", "content": "q"}]))
    assert err.value.reason == "circuit_open" and calls["n"] == before


def test_llm_sends_extra_body_and_records_rate_limit_headers():
    import json

    from ragcommon.metrics import LLM_RATELIMIT_REMAINING

    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json=OK, headers={"x-ratelimit-remaining-requests": "999",
                                                     "x-ratelimit-remaining-tokens": "7500"})

    asyncio.run(_llm(handler, extra_body={"reasoning_effort": "low"}).chat([{"role": "user", "content": "q"}]))
    assert seen["reasoning_effort"] == "low" and seen["model"] == "m"
    assert LLM_RATELIMIT_REMAINING.labels("m", "requests")._value.get() == 999
    assert LLM_RATELIMIT_REMAINING.labels("m", "tokens")._value.get() == 7500


def test_llm_omits_extra_fields_by_default():
    import json

    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json=OK)

    asyncio.run(_llm(handler).chat([{"role": "user", "content": "q"}]))
    assert "reasoning_effort" not in seen
