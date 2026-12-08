import json
import os
from pathlib import Path
import re
from time import perf_counter

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.main import create_app
from app.models.rag import TicketRAGRun
from app.services.ollama_client import OllamaError
from scripts.prepare_rag_demo import prepare_demo


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LOCAL_RAG_DEMO_TESTS") != "1",
    reason="Requires explicit local demo opt-in and LOCAL_RAG_DEMO_SETTINGS; never writes source data.",
)
CASES = json.loads(
    (Path(__file__).resolve().parents[1] / "evaluation" / "rag_demo_scenarios_v1.json").read_text()
)["cases"]
CASES.append({
    "id": "supported_multipart",
    "subject": "Password recovery email and expired reset link",
    "description": "I forgot my password and the reset email has not arrived. Which folders should I check? What should I do if the password reset link has expired?",
    "expected_document": "password_recovery.md",
})


@pytest.fixture(scope="module")
def local_demo(tmp_path_factory):
    source_path = os.environ["LOCAL_RAG_DEMO_SETTINGS"]
    source = Settings.model_validate_json(Path(source_path).read_text(encoding="utf-8"))
    settings = prepare_demo(tmp_path_factory.mktemp("demo-parent") / "runtime", source)
    observations = {"model": settings.ollama_model, "database_url": settings.database_url, "cases": []}
    try:
        with TestClient(create_app(settings)) as client:
            assert client.get("/api/health").json() == {"status": "ok"}
            assert client.get("/api/llm/health").json()["model_installed"]
            yield client, settings, observations
    finally:
        output = os.getenv("LOCAL_RAG_DEMO_REPORT")
        if output:
            Path(output).write_text(json.dumps(observations, indent=2), encoding="utf-8")


@pytest.mark.parametrize(
    "case", CASES + [CASES[-1], CASES[-1]],
    ids=[case["id"] for case in CASES] + ["supported_multipart-repeat-2", "supported_multipart-repeat-3"],
)
def test_real_isolated_demo(local_demo, monkeypatch, case):
    client, settings, observations = local_demo
    created = client.post("/api/tickets", json={
        "customer_name": "Synthetic isolated demo",
        "subject": case["subject"], "description": case["description"],
        "category": "general_inquiry", "priority": "medium",
    })
    assert created.status_code == 201, created.text
    ticket_id = created.json()["id"]
    original_generate = client.app.state.ollama_client.generate
    calls = []

    async def record_real_generation(prompt, **kwargs):
        started = perf_counter()
        call = {"system": kwargs.get("system")}
        call["response_schema"] = kwargs.get("response_schema")
        call["prompt"] = prompt
        calls.append(call)
        try:
            result = await original_generate(prompt, **kwargs)
            call["response"] = result.response
            return result
        except OllamaError as error:
            call["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            call["latency_seconds"] = perf_counter() - started

    monkeypatch.setattr(client.app.state.ollama_client, "generate", record_real_generation)
    started = perf_counter()
    generated = client.post(f"/api/tickets/{ticket_id}/generate-rag-response")
    observation = {
        "case": case["id"], "http_status": generated.status_code,
        "elapsed_seconds": perf_counter() - started,
        "ollama_calls": calls, "generation": generated.json(),
    }
    observations["cases"].append(observation)
    assert generated.status_code == 200, json.dumps(observation)
    payload = generated.json()
    assert payload["execution_mode"]["mode"] == "synthetic_demo"
    assert payload["execution_mode"]["profile"] == "synthetic-ten-v1"
    assert settings.rag_retrieval_min_similarity is None
    assert payload["rag_run"]["retrieval_threshold"] == 0.622269
    if case["expected_document"] is None:
        assert calls == []
        assert payload["generation_called"] is False
        assert payload["rag_run"]["status"] == "insufficient_evidence"
        assert payload["source_references"] == []
        assert payload["citation_validation_status"] == "not_generated"
    else:
        assert calls
        assert payload["rag_run"]["status"] == "completed", json.dumps(observation)
        assert payload["citation_validation_status"] == "validated"
        assert payload["source_references"]
        assert case["expected_document"] in {
            item["document_filename"] for item in payload["rag_run"]["sources"]
            if item["included_in_prompt"]
        }
        returned_refs = payload["source_references"]
        outputs = [json.loads(call["response"]) for call in calls if "response" in call]
        raw_refs = list(dict.fromkeys(
            source_id for output in outputs if "customer_response" in output
            for source_id in output["source_references"]
        ))
        assert returned_refs == raw_refs
        included = {
            item["source_id"] for item in payload["source_attributions"]
            if item["included_in_prompt"]
        }
        assert set(returned_refs) <= included
    saved = client.get(f"/api/tickets/{ticket_id}").json()
    assert saved["generated_response"] == payload["generated_response"]
    assert saved["final_response"] is None and saved["status"] == "open"
    history = client.get(f"/api/tickets/{ticket_id}/rag-response")
    assert history.status_code == 200
    assert history.json()["response"]["execution_mode"] == payload["execution_mode"]
    assert len(calls) <= (5 if case["id"] == "supported_multipart" else 2)
    draft = payload["generated_response"]
    assert not re.search(r"\b\d+\s*(?:business\s+)?(?:days?|hours?|%)\b", draft, re.I)
    if case["id"] == "refund":
        assert re.search(r"\b(?:review|eligibility|policy)\b", draft, re.I)
        assert not re.search(r"\brefund (?:is|has been) (?:approved|issued)\b", draft, re.I)
    if case["id"] == "partial":
        assert "refund" in draft.lower()
        assert re.search(r"\b(?:cannot|can't|not|unable|unsupported|unavailable)\b", draft, re.I)
        assert [part["status"] for part in payload["request_coverage"]] == ["supported", "unsupported"]
        assert payload["request_coverage"][1]["source_references"] == []
        assert payload["original_generated_response"] == payload["component_drafts"][0]["generated_response"]
        assert payload["original_generated_response"] in draft
        assert not payload["rag_run"]["retrieval_sufficient"]
    if case["id"] == "supported_multipart":
        assert [part["status"] for part in payload["request_coverage"]] == ["supported", "supported"]
        assert len(payload["component_drafts"]) == 2
        assert all(part["source_references"] for part in payload["component_drafts"])
        expired = payload["component_drafts"][1]["generated_response"]
        assert re.search(r"\b(?:new|fresh|newest)\b.*\b(?:reset|message|link)\b", expired, re.I)
        assert "expired" in expired.lower() or "expire" in expired.lower()
        assert not re.search(r"\bcontact(?:ing)?\b.*\bsupport\b", expired, re.I)
        assert all(part["retrieval"]["similarity_threshold"] == 0.622269 for part in payload["request_coverage"])
        assert len(payload["generation_attempts"]) == len([
            output for output in outputs if "customer_response" in output
        ])
        with client.app.state.session_factory() as session:
            internal_attempts = session.get(TicketRAGRun, payload["rag_run"]["id"]).result_snapshot["generation_attempts"]
        assert len(internal_attempts) == len(payload["generation_attempts"])
        assert all("raw_response" not in attempt for attempt in payload["generation_attempts"])
        for attempt in internal_attempts:
            if attempt["validated"]:
                draft = next(
                    part for part in payload["component_drafts"]
                    if part["request_id"] == attempt["request_id"]
                )
                raw = json.loads(attempt["raw_response"])
                assert raw["source_references"] == draft["source_references"]
                assert raw["customer_response"] == draft["generated_response"]
        assert all(
            call["response_schema"]["properties"]["source_references"]["minItems"] == 1
            for call in calls if call["response_schema"] is not None
        )
    observation["saved_without_approval"] = True
    observation["original_model_citations_preserved"] = True
    if case["id"] in {"password", "partial"}:
        edited = "Use the official password recovery option. Never send passwords or verification codes to support."
        approval = client.post(f"/api/tickets/{ticket_id}/final-response", json={
            "final_response": edited, "expected_updated_at": saved["updated_at"],
            "expected_review_token": saved["review_token"],
        })
        assert approval.status_code == 200, approval.text
        final = client.get(f"/api/tickets/{ticket_id}").json()
        assert final["status"] == "resolved" and final["final_response"] == edited
        assert final["generated_response"] == draft
        assert client.get(f"/api/tickets/{ticket_id}/rag-response").json()["response"] == payload
        observation["explicit_human_edit_approval_preserves_snapshot"] = True
    observation["passed"] = True


def test_default_unset_threshold_still_abstains(local_demo, monkeypatch):
    client, settings, _ = local_demo
    monkeypatch.setattr(settings, "rag_demo_mode_enabled", False)
    monkeypatch.setattr(settings, "rag_demo_profile", None)
    case = CASES[0]
    created = client.post("/api/tickets", json={
        "customer_name": "Synthetic standard-mode control",
        "subject": case["subject"], "description": case["description"],
        "category": "general_inquiry", "priority": "medium",
    })
    assert created.status_code == 201

    async def forbidden_generation(*args, **kwargs):
        pytest.fail("Default unset threshold must not call Ollama.")

    monkeypatch.setattr(client.app.state.ollama_client, "generate", forbidden_generation)
    response = client.post(f"/api/tickets/{created.json()['id']}/generate-rag-response")
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["generation_called"] is False
    assert result["execution_mode"]["mode"] == "standard"
    assert result["rag_run"]["retrieval_threshold"] is None
    assert result["rag_run"]["status"] == "insufficient_evidence"
