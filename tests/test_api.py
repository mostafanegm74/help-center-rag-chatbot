from fastapi.testclient import TestClient

from rag import api


def test_ask_endpoint(pipeline):
    api.state["pipeline"] = pipeline
    client = TestClient(api.app)
    assert client.get("/health").json()["status"] == "ok"

    r = client.post("/ask", json={"question": "Do you ship to Australia?"})
    body = r.json()
    assert r.status_code == 200
    assert body["handoff"] is False and "Australia" in body["answer"]
    assert body["citations"][0]["chunk_id"].startswith("international-shipping.md")

    assert client.post("/ask", json={"question": ""}).status_code == 422
