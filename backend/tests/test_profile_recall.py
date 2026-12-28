from api.orchestrator.loop import _saved_conditions
from api.schemas.chat import ChatRequest


def test_profile_recall_uses_only_current_profile(client):
    for names in (["AIDS", "Asthma"], ["Hypertension"], []):
        body = {"session_id": "synthetic", "message": "what disease i have?",
                "context": {"profile": {"conditions": names}}}
        result = client.post("/v1/chat", json=body).json()["blocks"][0]["text"]
        assert all(name in result for name in names)
        assert ("AIDS" in result) == ("AIDS" in names)
        assert "self-reported" in result if names else "don't see" in result


def test_profile_lookup_does_not_intercept_symptoms():
    assert _saved_conditions(ChatRequest(session_id="test", message="What disease do I have with a fever?")) is None
