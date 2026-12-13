import time

from flask import Flask

from backend.api import verification as jobs
from backend.api.verification import api


class FakeService:
    max_upload_bytes = 1024

    def verify_text(self, claim, original_language=None, top_k=5, progress_callback=None):
        if progress_callback:
            progress_callback({"stage": "test", "message": "Pipeline reached test stage", "status": "completed"})
        return {
            "original_claim": claim,
            "verdict": "UNVERIFIABLE",
            "confidence": 0,
            "evidence": [],
        }


class FakeRetriever:
    def health(self):
        return {"faiss_loaded": False, "faiss_entries": 0}


def make_client():
    app = Flask(__name__)
    app.extensions["verification_service"] = FakeService()
    app.extensions["retriever"] = FakeRetriever()
    app.register_blueprint(api)
    return app.test_client()


def test_async_verification_endpoint_completes_end_to_end():
    client = make_client()
    started = client.post("/api/v1/verify/start", json={"mode": "text", "claim": "test claim"})
    assert started.status_code == 202
    job_id = started.get_json()["job_id"]

    deadline = time.monotonic() + 3
    job = None
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/verify/progress/{job_id}")
        assert response.status_code == 200
        job = response.get_json()
        if job["status"] != "running":
            break
        time.sleep(0.01)

    assert job is not None
    assert job["status"] == "completed"
    assert job["result"]["original_claim"] == "test claim"
    assert any(event["stage"] == "test" for event in job["events"])


def test_job_event_history_is_bounded():
    job_id = jobs.create_job()
    for index in range(jobs.MAX_JOB_EVENTS + 25):
        jobs.append_job_event(job_id, {"message": str(index)})

    job = jobs.get_job(job_id)
    assert len(job["events"]) == jobs.MAX_JOB_EVENTS
    assert job["events"][0]["sequence"] == 26
    assert job["events"][-1]["sequence"] == jobs.MAX_JOB_EVENTS + 25
    jobs.finish_job(job_id, result={"ok": True})


def test_terminal_jobs_expire(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(jobs.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(jobs, "JOB_TTL_SECONDS", 10)
    job_id = jobs.create_job()
    jobs.finish_job(job_id, result={"ok": True})
    assert jobs.get_job(job_id)["status"] == "completed"

    now[0] += 11
    assert jobs.get_job(job_id) is None
