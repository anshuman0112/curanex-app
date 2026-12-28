"""Doctor module API: locked without the doctor key; answers keep only library-supported, cited statements."""

from unittest.mock import patch

import pytest

PASSAGES = [
    {"id": "p1", "source": "StatPearls", "title": "Community-Acquired Pneumonia", "section": "Evaluation", "url": "u1", "licence": "CC BY-NC-ND 4.0",
     "part": 1, "text": "Chest radiography is required to confirm the diagnosis of community-acquired pneumonia in patients with cough, fever and dyspnea. "
                        "A complete blood count and pulse oximetry should be obtained."},
    {"id": "p2", "source": "StatPearls", "title": "Tuberculosis", "section": "Evaluation", "url": "u2", "licence": "CC BY-NC-ND 4.0",
     "part": 1, "text": "Sputum smear microscopy and nucleic acid amplification testing are used when cough lasts more than two weeks."},
]
CASE = {"patient": {"age": 45, "sex": "male"}, "symptoms": "fever for 3 days, a lot of cough, difficulty breathing"}


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("DOCTOR_DEV_KEY", "test-doctor-key")
    return {"X-Doctor-Key": "test-doctor-key"}


def test_locked_without_key(client, monkeypatch):
    monkeypatch.delenv("DOCTOR_DEV_KEY", raising=False)
    assert client.post("/doctor/tests", json=CASE).status_code == 403


def test_wrong_key_is_refused(client, key):
    assert client.post("/doctor/tests", json=CASE, headers={"X-Doctor-Key": "patient-guess"}).status_code == 403


def test_tests_keep_only_supported_cited_items(client, key):
    reply = {"tests": [
        {"test": "Chest X-ray", "text": "Chest radiography is required to confirm community-acquired pneumonia with cough, fever and dyspnea.", "cite": ["p1"]},
        {"test": "Pulse oximetry", "text": "Complete blood count and pulse oximetry should be obtained.", "cite": ["p1"]},
        {"test": "CT brain", "text": "A CT scan of the brain is always needed.", "cite": ["p1"]},
        {"test": "Made-up test", "text": "Serum unicorn levels.", "cite": ["p9"]},
    ]}
    with patch("api.knowledge.answer.search", return_value=PASSAGES), patch("api.knowledge.answer.ask_json", return_value=reply), \
            patch("api.knowledge.answer._online_reference", return_value=[]) as lookup:
        r = client.post("/doctor/tests", json=CASE, headers=key)
    body = r.json()
    assert r.status_code == 200
    lookup.assert_called_once_with(PASSAGES[0]["title"])
    assert [t["test"] for t in body["tests"]] == ["Chest X-ray", "Pulse oximetry"]
    assert body["dropped"] == 2
    assert body["tests"][0]["sources"][0]["title"] == "Community-Acquired Pneumonia"


def test_unsupported_diagnosis_goes_to_also_consider(client, key):
    replies = iter([{"candidates": ["Community-acquired pneumonia", "Dengue"]},
                    {"evidence": [{"text": "Cough, fever and dyspnea fit community-acquired pneumonia.", "cite": ["p1"]}]},
                    {"evidence": [{"text": "Dengue causes cough.", "cite": ["p1"]}]}])
    with patch("api.knowledge.answer.search", return_value=PASSAGES[:1]), patch("api.knowledge.answer.ask_json", side_effect=lambda *a, **k: next(replies)):
        body = client.post("/doctor/differential", json=CASE, headers=key).json()
    assert [d["disease"] for d in body["supported"]] == ["Community-acquired pneumonia"]
    assert body["also_consider"] == []


def test_treatment_asks_for_missing_details_first(client, key):
    body = client.post("/doctor/treatment", json={"case": CASE, "disease": "Community-acquired pneumonia"}, headers=key).json()
    assert body["medicines"] == [] and "weight_kg" in body["missing_info"] and "allergies" in body["missing_info"]


def test_emergency_rules_still_fire(client, key):
    case = {**CASE, "symptoms": "crushing chest pain and cannot breathe"}
    with patch("api.knowledge.answer.search", return_value=[]):
        body = client.post("/doctor/tests", json=case, headers=key).json()
    assert body["emergency"]


def test_contraindicated_medicine_is_a_caution_and_unnamed_medicine_is_dropped(client, key):
    passages = [{"id": "k1", "source": "StatPearls", "title": "Chronic Kidney Disease", "section": "Treatment / Management", "url": "u", "licence": "CC BY-NC-ND 4.0",
                 "part": 1, "text": "Metformin is contraindicated when the eGFR is less than 30. Ramipril slows the progression of diabetic kidney disease."}]
    reply = {"plan": [], "referral": [], "medicines": [
        {"name": "metformin", "text": "Metformin is contraindicated when the eGFR is less than 30.", "cite": ["k1"]},
        {"name": "ramipril", "text": "Slows the progression of diabetic kidney disease.", "cite": ["k1"]},
        {"name": "empagliflozin", "text": "Slows the progression of diabetic kidney disease.", "cite": ["k1"]},  # not named in the passage
    ]}
    full = {**CASE, "patient": {"age": 61, "sex": "male", "weight_kg": 70, "kidney_disease": True, "liver_disease": False, "allergies": [], "current_medicines": []}}
    with patch("api.knowledge.answer.search", return_value=passages), patch("api.knowledge.answer.ask_json", return_value=reply), \
         patch("api.knowledge.answer.medicine_card", side_effect=lambda n, p: {"medicine": n, "found": False, "note": ""}):
        body = client.post("/doctor/treatment", json={"case": full, "disease": "CKD"}, headers=key).json()
    assert [m["label"]["medicine"] for m in body["medicines"]] == ["ramipril"]
    assert body["cautions"][0]["text"].startswith("metformin")
    assert body["dropped"] == 1


def test_open_access_opens_the_ai_workspace_only(client, monkeypatch):
    monkeypatch.delenv("DOCTOR_DEV_KEY", raising=False)
    monkeypatch.setenv("DOCTOR_OPEN_ACCESS", "1")
    assert client.get("/doctor/access").json() == {"open": True}
    with patch("api.knowledge.answer.search", return_value=PASSAGES), patch("api.knowledge.answer.ask_json", return_value={"tests": []}):
        assert client.post("/doctor/tests", json=CASE).status_code == 200
    assert client.get("/doctor/cases").status_code in (401, 403)  # shared patient records still need a doctor login


def test_chat_keeps_cited_points_and_strips_ai_doses(client, key):
    reply = {"answer": [{"text": "Chest radiography is required to confirm community-acquired pneumonia.", "cite": ["p1"]},
                        {"text": "Give amoxicillin 500 mg three times a day.", "cite": ["p1"]}],
             "general": ["Consider local resistance patterns.", "Azithromycin 500 mg once a day."]}
    with patch("api.knowledge.answer.search", return_value=PASSAGES), patch("api.knowledge.answer.ask_json", return_value=reply):
        body = client.post("/doctor/ask", json={"case": CASE, "question": "Do I need an X-ray?", "history": []}, headers=key).json()
    assert [a["text"] for a in body["answer"]] == ["Chest radiography is required to confirm community-acquired pneumonia."]
    assert body["general"] == []
    assert body["dropped"] == 3


def test_pin_check_and_wrong_pin_lockout(client, monkeypatch):
    from api.routers import doctor
    monkeypatch.setenv("DOCTOR_DEV_KEY", "9137")
    doctor._fails.clear()
    assert client.get("/doctor/check", headers={"X-Doctor-Key": "9137"}).json() == {"ok": True}
    assert client.get("/doctor/check").status_code == 403
    for _ in range(doctor.FAIL_LIMIT):
        assert client.get("/doctor/check", headers={"X-Doctor-Key": "1234"}).status_code == 403
    assert client.get("/doctor/check", headers={"X-Doctor-Key": "9137"}).status_code == 429  # locked even for the right PIN
    doctor._fails.clear()


def test_reference_failure_is_retryable(client, key):
    from api.knowledge.library import LibraryUnavailable
    with patch("api.knowledge.search.hosted_index", side_effect=LibraryUnavailable("Library offline")), \
            patch.dict("os.environ", {"HOSTED_DOCTOR_LIBRARY": "1"}):
        r = client.post("/doctor/tests", json=CASE, headers=key)
    assert r.status_code == 503 and r.json()["detail"] == "Library offline"

def test_short_fever_with_history_asks_for_exam_instead_of_broad_panel(client, key):
    case = {"patient": {"age": 32, "sex": "male", "current_medicines": ["dolo"]},
            "symptoms": "fever from 3 days and 102 degree", "history": "liitle cough and vomiting and nose watering"}
    with patch("api.knowledge.answer.search") as search, patch("api.knowledge.answer.ask_json") as generate:
        result = client.post("/doctor/tests", json=case, headers=key).json()
    assert result["tests"] == [] and "temperature" in result["note"]
    options = result["conditional_tests"]
    assert [t["test"] for t in options] == ["Influenza testing", "Chest X-ray"]
    assert all(t["sources"][0]["url"].startswith("https://www.cdc.gov/") for t in options)
    search.assert_not_called()
    generate.assert_not_called()


def test_history_is_searched_and_unrelated_workups_are_rejected(client, key):
    case = {**CASE, "symptoms": "fever for three days", "history": "cough, dyspnea and crackles"}
    unrelated = PASSAGES[0] | {"id": "p3", "title": "Fever of Unknown Origin",
                "text": "A patient with cough and fever should have an abdominal CT scan."}
    reply = {"tests": [
        {"test": "Abdominal CT scan", "text": unrelated["text"], "cite": ["p3"]},
        {"test": "HIV testing", "text": PASSAGES[0]["text"], "cite": ["p1"]},
        {"test": "Chest X-ray", "text": PASSAGES[0]["text"], "cite": ["p1"]},
    ]}
    with patch("api.knowledge.answer.search", return_value=[unrelated, PASSAGES[0]]) as lookup, \
            patch("api.knowledge.answer.ask_json", return_value=reply) as ai, \
            patch("api.knowledge.answer._online_reference", return_value=[]):
        result = client.post("/doctor/tests", json=case, headers=key).json()
    assert "crackles" in lookup.call_args.args[0]
    assert "Fever of Unknown Origin" not in ai.call_args.args[1]
    assert [item["test"] for item in result["tests"]] == ["Chest X-ray"]


def test_no_unsourced_clinical_chat(client, key):
    with patch("api.knowledge.answer.search", return_value=[]), patch("api.knowledge.answer.ask_json") as generate:
        data = client.post("/doctor/ask", json={"case": CASE, "question": "Could it be pneumonia?"}, headers=key).json()
    assert data["answer"] == data["general"] == []
    assert data["note"]
    generate.assert_not_called()

def test_chat_medicine_review_uses_diagnosis_and_patient_fields(client, key):
    case = {"symptoms": "severe cough", "patient": {"age": 35, "sex": "male", "weight_kg": 67,
            "allergies": [], "current_medicines": ["dolo"]}}
    request = {"case": case, "question": "suggest some medicine"}
    with patch("api.knowledge.answer.search") as search:
        first = client.post("/doctor/ask", json=request, headers=key).json()
        assert first["review_requested"] and "working diagnosis" in first["note"]
        request["working_diagnosis"] = "Acute bronchitis"
        review = client.post("/doctor/ask", json=request, headers=key).json()["review"]
        assert review["missing_info"] == ["kidney_disease", "liver_disease"]
        search.assert_not_called()
    case["patient"].update(kidney_disease=False, liver_disease=False)
    text = "Examplemedicine is used for acute bronchitis."
    passage = PASSAGES[0] | {"title": "Acute bronchitis", "text": text}
    reply = {"medicines": [{"name": "Examplemedicine", "text": text, "cite": ["p1"]},
                           {"name": "Invented", "text": text, "cite": ["p1"]}]}
    with patch("api.knowledge.answer.search", return_value=[passage]), \
            patch("api.knowledge.answer.ask_json", return_value=reply) as ai, \
            patch("api.knowledge.answer.medicine_card", return_value={"medicine": "Examplemedicine", "found": False}):
        review = client.post("/doctor/ask", json=request, headers=key).json()["review"]
        assert "current_medicines: dolo" in ai.call_args.args[1]
        assert [m["label"]["medicine"] for m in review["medicines"]] == ["Examplemedicine"]
        case["patient"]["allergies"] = ["Examplemedicine"]
        review = client.post("/doctor/ask", json=request, headers=key).json()["review"]
        assert not review["medicines"] and review["cautions"]


def test_report_notes_and_values_reach_differential_and_emergency_checks(client, key):
    case = {**CASE, "report_notes": "cough is high", "report": {"WBC": 0, "Temperature": "102 F"}}
    with patch("api.knowledge.answer.ask_json", return_value={"candidates": []}) as ai:
        client.post("/doctor/differential", json=case, headers=key)
        prompt = ai.call_args.args[1]
        assert "cough is high" in prompt and "WBC 0" in prompt and "102 F" in prompt
    case["report_notes"] = "cannot breathe"
    data = client.post("/doctor/ask", json={"case": case, "question": "suggest medicine"}, headers=key).json()
    assert data["emergency"] and not data.get("review")


def test_no_adult_guidance_for_child_or_negated_cough(client, key):
    for age, history in [(6, "cough"), (32, "no cough")]:
        case = {"patient": {"age": age, "sex": "male"}, "symptoms": "fever for three days", "history": history}
        assert not client.post("/doctor/tests", json=case, headers=key).json().get("conditional_tests")


def test_provider_rate_limit_does_not_block_doctor_requests(monkeypatch):
    import httpx
    from api.knowledge import llm

    monkeypatch.setattr(llm, "_cooldown_until", 0.0)
    response = httpx.Response(429, headers={"Retry-After": "60"}, request=httpx.Request("POST", "https://example.org"))
    with patch.object(llm, "llm_configured", return_value=True), patch.object(llm.cache, "get", return_value=None), \
            patch.object(llm.httpx, "post", return_value=response) as post, patch.object(llm.time, "sleep") as sleep:
        assert llm.ask_json("system", "case") is None
        assert llm.ask_json("system", "another case") is None
        post.assert_called_once()
        sleep.assert_not_called()


def test_reference_mode_doctor_workflow(client, key):
    case = {"symptoms": "fever and cough for 3 days", "history": "nose watering",
            "patient": {"age": 32, "sex": "male", "weight_kg": 70, "kidney_disease": False,
                        "liver_disease": False, "allergies": [], "current_medicines": ["dolo"]}}
    hit = PASSAGES[0] | {"title": "Acute Bronchitis", "section": "History and Physical",
                         "text": "Acute bronchitis commonly presents with cough and sometimes fever."}
    management = hit | {"section": "Treatment / Management", "text": "Acute bronchitis is typically a self-limiting condition."}
    with patch("api.knowledge.answer.ask_json", return_value=None), \
            patch("api.knowledge.references.chapters", return_value=[hit]), \
            patch("api.knowledge.answer.chapters", return_value=[management]), \
            patch("api.knowledge.answer.medicine_card", return_value={"medicine": "dextromethorphan", "found": False}):
        tests = client.post("/doctor/tests", json=case, headers=key).json()
        assert tests["conditional_tests"][0]["sources"]
        diff = client.post("/doctor/differential", json=case, headers=key).json()
        assert diff["supported"][0]["evidence"][0]["text"] == hit["text"]
        req = {"case": case, "question": "suggest some medicine", "working_diagnosis": "Acute bronchitis"}
        review = client.post("/doctor/ask", json=req, headers=key).json()["review"]
        assert review["medicines"][0]["sources"][0]["source"] == "CDC"
        assert review["plan"][0]["text"] == management["text"]
        case["patient"]["allergies"] = ["dextromethorphan"]
        assert not client.post("/doctor/ask", json=req, headers=key).json()["review"]["medicines"]


def test_condition_catalog_and_standalone_review(client, key):
    title = "Dengue Fever"
    evaluation = PASSAGES[0] | {"title": title, "text": "The diagnosis requires appropriate laboratory testing."}
    management = evaluation | {"id": "t1", "section": "Treatment / Management"}
    with patch("api.knowledge.answer.clinical_titles", return_value={"dengue fever": title}), \
            patch("api.knowledge.answer.chapters", side_effect=[[evaluation], [management]]), \
            patch("api.knowledge.answer.ask_json") as generate:
        assert client.post("/doctor/topics", headers=key).json() == [title]
        result = client.post("/doctor/treatment", json={"disease": "dengue"}, headers=key).json()
        assert result["evaluation"]["conditional_tests"][0]["why"] == evaluation["text"]
        assert result["reading"][0]["section"] == "Treatment / Management"
        assert result["medicines"] == []
        generate.assert_not_called()


def test_explicit_chat_topic_beats_old_diagnosis_and_never_guesses(client, key):
    with patch("api.knowledge.answer.clinical_titles", return_value={"influenza": "Influenza"}), \
            patch("api.knowledge.answer.chapters", return_value=[]) as lookup, \
            patch("api.knowledge.answer.ask_json") as generate:
        req = {"case": CASE, "question": "suggest tests and medicines for Unknown XYZ?", "working_diagnosis": "Influenza"}
        review = client.post("/doctor/ask", json=req, headers=key).json()["review"]
        assert review["disease"] == "Unknown XYZ"
        assert not review["medicines"] and not review["evaluation"]["conditional_tests"]
        assert "exact treatment" in review["note"]
        req["question"] = "dengue tests?"
        client.post("/doctor/ask", json=req, headers=key)
        lookup.assert_called_with(["Dengue Fever"], "Evaluation")
        generate.assert_not_called()


def test_home_remedies_followup_during_outage(client, key):
    req = {"case": {"patient": {"age": 32, "allergies": []}, "symptoms": "Cough for three days, runny nose"},
           "working_diagnosis": "Acute Bronchitis", "question": "what all home remedies it should take",
           "history": [{"role": "doctor", "text": "suggest some medicine"}]}
    with patch("api.knowledge.answer.ask_json", return_value=None) as model, patch("api.knowledge.answer.search") as search:
        def ask():
            return client.post("/doctor/ask", json=req, headers=key).json()
        result = ask()
        assert "humidifier" in result["answer"][0]["text"]
        assert "saline" in result["answer"][0]["text"]
        assert "soup" not in result["answer"][0]["text"]
        assert "honey" in result["answer"][0]["text"]
        assert result["answer"][0]["sources"][0]["source"] == "CDC"
        assert "breathing" in result["note"]
        assert not result.get("review_requested")
        req["case"]["patient"]["allergies"] = ["honey"]
        assert "honey" not in ask()["answer"][0]["text"]
        req["question"] = "home remedies for influenza?"
        assert ask()["answer"][0]["sources"][0]["title"] == "Influenza"
        req["case"]["symptoms"] = "Cough and difficulty breathing"
        assert not ask()["answer"]
        req["case"]["symptoms"] = "cannot breathe"
        assert ask()["emergency"]
        assert model.call_count == 3  # warning signs bypass the model
        search.assert_not_called()


def test_home_care_does_not_reuse_wrong_diagnosis(client, key):
    req = {"case": {"patient": {"age": 32}, "symptoms": "cough for three days"},
           "question": "home treatment for Unknown XYZ?", "working_diagnosis": "Acute Bronchitis"}
    with patch("api.knowledge.answer.chapters", return_value=[]) as lookup:
        result = client.post("/doctor/ask", json=req, headers=key).json()
        lookup.assert_called_once_with(["Unknown XYZ"], "Deterrence and Patient Education")
        assert not result["answer"] and "self-care" in result["note"]

def test_home_care_model_selects_only_supplied_items(client, key):
    req = {"case": {"patient": {"age": 32, "allergies": []}, "symptoms": "cough"},
           "working_diagnosis": "Acute Bronchitis", "question": "What can help my cough at home?"}
    with patch("api.knowledge.answer.ask_json", return_value={"items": [3], "text": "invented remedy"}):
        result = client.post("/doctor/ask", json=req, headers=key).json()
        text = result["answer"][0]["text"]
        assert "honey" in text and "invented" not in text and "humidifier" not in text
        assert "breathing" in result["note"]


def test_home_food_followup_is_patient_friendly_and_respects_limits(client, key):
    req = {"case": {"patient": {"age": 32}, "symptoms": "cough and sore throat"},
           "question": "Should I avoid cold items and drink soup?", "working_diagnosis": "Acute Bronchitis"}
    with patch("api.knowledge.answer.ask_json", return_value=None):
        reply = client.post("/doctor/ask", json=req, headers=key).json()["answer"][0]
        assert "warm soup" in reply["text"] and "If cold drinks irritate" in reply["text"]
        assert any(ref["source"] == "Mayo Clinic" for ref in reply["sources"])
        req["case"]["patient"]["kidney_disease"] = True
        reply = client.post("/doctor/ask", json=req, headers=key).json()
        assert not reply["answer"] and "fluid restrictions" in reply["note"]
