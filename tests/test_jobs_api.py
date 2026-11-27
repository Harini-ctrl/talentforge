from fastapi.testclient import TestClient

JOB = {
    "title": "Backend Engineer",
    "description": "Build Python services.",
    "scorecard": {
        "requirements": [
            {"name": "Python", "kind": "must_have", "weight": 3},
            {"name": "Kubernetes", "kind": "nice_to_have", "weight": 1},
        ]
    },
}

CANDIDATE = {
    "name": "Asha Rao",
    "email": "asha@example.com",
    "resume_text": "5 years of Python backend work.",
}


def _create_job(client: TestClient) -> str:
    response = client.post("/jobs", json=JOB)
    assert response.status_code == 201
    return response.json()["id"]


def test_create_and_get_job_round_trips_scorecard(client: TestClient) -> None:
    job_id = _create_job(client)

    body = client.get(f"/jobs/{job_id}").json()

    assert body["title"] == "Backend Engineer"
    names = [r["name"] for r in body["scorecard"]["requirements"]]
    assert names == ["Python", "Kubernetes"]
    assert body["scorecard"]["requirements"][0]["weight"] == 3


def test_list_jobs_returns_created_job(client: TestClient) -> None:
    job_id = _create_job(client)

    ids = [j["id"] for j in client.get("/jobs").json()]

    assert job_id in ids


def test_get_missing_job_is_404(client: TestClient) -> None:
    assert client.get("/jobs/does-not-exist").status_code == 404


def test_duplicate_requirement_names_are_rejected(client: TestClient) -> None:
    bad = {
        **JOB,
        "scorecard": {"requirements": [{"name": "Python"}, {"name": "python"}]},
    }
    assert client.post("/jobs", json=bad).status_code == 422


def test_add_and_list_candidates(client: TestClient) -> None:
    job_id = _create_job(client)

    created = client.post(f"/jobs/{job_id}/candidates", json=CANDIDATE)
    assert created.status_code == 201
    assert created.json()["status"] == "new"

    listed = client.get(f"/jobs/{job_id}/candidates").json()
    assert [c["name"] for c in listed] == ["Asha Rao"]


def test_candidate_response_never_exposes_resume_text(client: TestClient) -> None:
    job_id = _create_job(client)
    body = client.post(f"/jobs/{job_id}/candidates", json=CANDIDATE).json()

    assert "resume_text" not in body


def test_add_candidate_to_missing_job_is_404(client: TestClient) -> None:
    response = client.post("/jobs/nope/candidates", json=CANDIDATE)
    assert response.status_code == 404


def test_invalid_email_is_rejected(client: TestClient) -> None:
    job_id = _create_job(client)
    bad = {**CANDIDATE, "email": "not-an-email"}
    assert client.post(f"/jobs/{job_id}/candidates", json=bad).status_code == 422
