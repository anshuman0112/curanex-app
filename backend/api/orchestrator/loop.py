"""Orchestrator (WORKFLOW.md B6-B20): model search -> LLM tool loop -> worker -> explanation -> blocks.

Paths:
- Follow-up with model_id + form_values/image_id: run that model directly, then explain.
- No model above the search threshold: the LLM answers directly.
- Candidates found: the LLM gets one tool per candidate plus request_user_input / request_image (max N calls).
- No LLM available: deterministic fallback asks for the top candidate's inputs, and results are explained
  from a fixed template, so the model flow still works.
The safety post-check runs on every text block."""
import base64
import json
import re

from api import vision
from api.clients import workers
from api.clients.llm import call_llm, chat_completion, llm_configured
from api.core.config import get_settings
from api.core.logging import log
from api.orchestrator import tools as T
from api.orchestrator.care import care_blocks, is_care_turn
from api.orchestrator.prompts import REPORT, SYSTEM, TOOLS, VOICE
from api.orchestrator.retriever import search
from api.registry import get_routable
from api.reports import MAX_CHARS, REPORT_CHECKS, find_values
from api.safety import post_check
from api.schemas.chat import ChatRequest
from api.uploads_store import load_image

NO_LLM = ("The AI model isn't configured on the server yet (set LLM_API_KEY). "
          "The app, safety checks and SOS work; answers will appear once the key is added.")

CARE_CHECK_SCORE = 0.40  # stricter than search alone, because this adds a card to a plan the patient already has


def _text(text: str) -> dict:
    return {"type": "text", "text": post_check(text)}


def _profile(req: ChatRequest) -> dict:
    profile = (req.context or {}).get("profile")
    return profile if isinstance(profile, dict) else {}


def _system(req: ChatRequest, extra: str = "") -> str:
    s = SYSTEM + extra + (VOICE if req.via == "voice" else "")
    return s + "\n\nUser context:\n" + json.dumps(req.context or {}, ensure_ascii=False)[:4000]


def _history(req: ChatRequest) -> list[dict]:
    return [t.model_dump() for t in req.history[-10:]]


def explain_report(req: ChatRequest) -> list[dict]:
    """Plain-language reading of a report, then any check it can pre-fill. Values stay editable, because reading can slip."""
    text = (req.report_text or "")[:MAX_CHARS]
    msgs = [*_history(req), {"role": "user", "content": req.message or "Please explain my report."}]
    blocks = [_text(call_llm(msgs, _system(req, REPORT.format(report=text))) or NO_LLM)]
    found = find_values(text)
    for model_id, wanted in REPORT_CHECKS:
        entry = get_routable(model_id)
        keys = sorted(wanted & found.keys())
        if entry and keys:
            pre = T.prefill(entry, _profile(req))
            required = entry["input_schema"].get("required") or []
            fields = keys + [k for k in required if k not in pre and k not in keys]
            blocks.append(T.form_request_block(entry, fields, pre, {k: found[k] for k in keys}))
    return blocks


def _saved_conditions(req: ChatRequest) -> str | None:
    question = re.sub(r"\s+", " ", req.message.lower().strip().rstrip("?.! "))
    question = re.sub(r"\b(?:diesase|diesease|desease|disese|diseas)(s?)\b", r"disease\1", question)
    if not re.fullmatch(
        r"(?:please )?(?:(?:can|could) you )?(?:tell me |remind me )?"
        r"(?:(?:what|which) (?:health |medical )?(?:diseases?|diseas|conditions?|illness(?:es)?|health problems?) "
        r"(?:(?:do |did )?i (?:have|had|saved?|added?|entered?|listed?|recorded?)|are (?:saved|listed|recorded))"
        r"|(?:what (?:are|is)|list|show(?: me)?|remember) my (?:saved |known |medical |health )?(?:diseases?|conditions?|illness(?:es)?|health problems?)"
        r"|(?:what|which) (?:illness|disease|condition) (?:have i got|am i suffering from)"
        r"|what(?:'s| is) (?:my diagnosis|in my medical history))"
        r"(?: (?:in|on|from) my (?:health |medical )?(?:profile|records?|history))?(?: please)?",
        question,
    ):
        return None
    saved = _profile(req).get("conditions")
    names = [name.strip() for name in saved if isinstance(name, str) and name.strip()] if isinstance(saved, list) else []
    if not names:
        return "I don't see any conditions saved in this profile. You can add them under Conditions in your profile."
    return "You listed these conditions in your profile: " + ", ".join(names) + ". These are self-reported entries, not a diagnosis."


def orchestrate(req: ChatRequest, owner_id: int | None = None) -> list[dict]:
    if not (req.report_text or req.model_id or req.image_id or req.form_values):
        saved = _saved_conditions(req)
        if saved:
            return [_text(saved)]
    # Handle device-only questions before searching for symptom matches.
    if not req.report_text and not req.model_id and re.fullmatch(
        r"(?:(?:i have no [a-z ]{1,48},? )?just (?:a )?question about my (?:smart)?watch|"
        r"(?:how (?:do|can) i |help me )?(?:sync|connect|pair) (?:my |a )?(?:smart)?watch)[?.! ]*",
        req.message.strip(), re.I,
    ):
        return [{"type": "text", "text": "Open Smartwatch from Home, select your device, and follow the sync instructions."}]
    if req.report_text:
        return explain_report(req)
    if req.model_id and (req.form_values or req.image_id):
        entry = get_routable(req.model_id)
        if entry is None:
            return [_text("That screening model isn't available right now. Please describe your symptoms instead.")]
        return run_model(entry, req, {k: v for k, v in (req.form_values or {}).items() if v not in (None, "")}, owner_id)

    if req.model_id:  # chosen from the attach menu: ask for what that model needs, with no search and no AI call
        entry = get_routable(req.model_id)
        if entry is not None:
            return ask_for_inputs(entry, req)

    if re.search(r"\bchest\s+x[ -]?ray\b", req.message, re.I):
        return [_text("There is no active chest X-ray screening model. Please have a radiologist review the scan.")]
    recent = " ".join(t.content[:300] for t in req.history[-2:])
    candidates = search(req.message, context=recent)
    log.info("model_search", candidates=[(m["id"], round(score, 3)) for m, score in candidates])
    if is_care_turn(req) and llm_configured():
        care = care_blocks(req, may_ask=not candidates)
        if care:
            blocks, full_plan = care
            if full_plan and candidates and candidates[0][1] >= CARE_CHECK_SCORE:  # a tested check for the same worry follows the plan
                blocks.append(ask_for_inputs(candidates[0][0], req)[-1])
            return blocks
    if not candidates:
        return answer_directly(req)
    if not llm_configured():
        return ask_for_inputs(candidates[0][0], req)
    return tool_loop(req, [m for m, _ in candidates], owner_id)


def answer_directly(req: ChatRequest) -> list[dict]:
    msgs = _history(req) + [{"role": "user", "content": req.message or "(user sent inputs)"}]
    return [_text(call_llm(msgs, _system(req)) or NO_LLM)]


def _intro(reason: str | None, fallback: str) -> str:
    """The LLM's lead-in, unless it sent a fragment ("to estimate your risk") rather than a sentence."""
    r = (reason or "").strip()
    return r if r[:1].isupper() and r[-1:] in ".?!" and not r.startswith("To ") else fallback


def ask_for_inputs(entry: dict, req: ChatRequest, reason: str | None = None) -> list[dict]:
    """Form or upload card for a model, with profile values pre-filled."""
    if T.is_image_model(entry):
        return [_text(_intro(reason, f"I can run a screening check ({T.model_name(entry)}) if you upload an image.")),
                T.upload_request_block(entry)]
    pre = T.prefill(entry, _profile(req))
    missing = T.missing_fields(entry, pre) or [k for k in (entry["input_schema"].get("required") or []) if k not in pre]
    return [_text(_intro(reason, f"I can run a quick screening check ({T.model_name(entry)}). I need a few details.")),
            T.form_request_block(entry, T.form_fields(entry, missing, pre), pre)]


def _image_fallback(entry: dict, image: bytes) -> list[dict]:
    """Report observations separately. Do not fabricate a model score."""
    seen = vision.identify(image, attempts=1, timeout=16)
    kind = seen.get("kind", "unknown")
    if vision.route(kind, seen.get("body_part", "")) != entry["id"]:
        return [_text("No screening result. The AI reader could not confirm the requested image type. "
                      "Please try a clear, well-lit photo of the requested area."), T.upload_request_block(entry)]
    observations = [line for line in seen.get("findings", []) if isinstance(line, str) and line.strip()]
    if not observations:
        return [_text("No screening result. The AI reader could not describe the photo. Please retake it."), T.upload_request_block(entry)]
    return [_text("AI image description only. No screening score was produced. "
                  + " ".join(observations)[:600] + " This cannot confirm or rule out disease. Please have a clinician review the image.")]


def _predict(entry: dict, req: ChatRequest, inputs: dict, owner_id: int | None = None) -> dict | list[dict]:
    """Prediction dict, or blocks to return instead (missing inputs / errors)."""
    inputs = T.coerce(entry, {**T.prefill(entry, _profile(req)), **inputs})
    if T.is_image_model(entry):
        image = load_image(req.image_id or "", owner_id)
        if image is None:
            return ask_for_inputs(entry, req, "This image has expired or isn't accessible. Please upload it again.")
        # Only the arm model has a study-level operating point. Never trust a client-supplied array of pixels.
        inputs.pop("additional_views", None)
        if req.additional_views and entry.get("upload_kind") != "bone_xray":
            return [_text("This model requires one image. Please submit a single image.")]
        views = [image]
        total_bytes = len(image)
        for view_id in req.additional_views:
            view = load_image(view_id, owner_id)
            if not view or view in views:
                return [_text("Choose different views of the same study and upload them again."), T.upload_request_block(entry)]
            total_bytes += len(view)
            if total_bytes > 12 * 1024 * 1024:
                return [_text("Please limit the complete study to 12 MB."), T.upload_request_block(entry)]
            views.append(view)
        if entry.get("upload_kind") in {"bone_xray", "knee_xray"}:
            for view in views:
                seen = vision.identify(view, attempts=1, timeout=12 / len(views))
                if vision.route(seen["kind"], seen.get("body_part", "")) != entry["id"]:
                    return [_text("I could not confirm that this X-ray matches the selected body area. "
                              "No screening was run. Please check the image and try again."), T.upload_request_block(entry)]
        inputs["image_b64"] = base64.b64encode(image).decode()
        if len(views) > 1:
            inputs["additional_views"] = [base64.b64encode(view).decode() for view in views[1:]]
    else:
        missing = T.missing_fields(entry, inputs)
        if missing:
            pre = T.prefill(entry, _profile(req))
            return [_text("I still need a few details to run this check."),
                    T.form_request_block(entry, T.form_fields(entry, missing, pre), pre)]
    try:
        prediction = workers.predict(entry.get("worker", "tabular"), entry["id"], inputs)
        if (entry.get("upload_kind") == "dental_photo" and prediction.get("warnings")
                and T.is_image_model(entry)):
            if req.allow_vision_fallback:
                return _image_fallback(entry, image)
            return [_text("The model couldn't see the teeth clearly enough for a reliable result. Try a closer, well-lit photo."),
                    T.upload_request_block(entry)]
        return prediction
    except workers.WorkerError as e:
        log.warning("worker_error", model_id=entry["id"], status=e.status)
        if e.status == 422:
            return [_text(f"I couldn't use those inputs: {e}. Please check them and try again.")]
        if (req.allow_vision_fallback and T.is_image_model(entry)
                and entry.get("upload_kind") in {"dental_photo", "skin_photo"}):
            return _image_fallback(entry, image)
        return [_text("The screening model is unavailable right now. Please try again in a minute, "
                      "or describe your symptoms and I'll help without it.")]


def explain(block: dict) -> str:
    # Screening scores can be rescaled around a threshold and are not personal odds.
    return (f"The {block['model_name']} model's estimate is \"{block['label']}\". "
            f"This is a screening estimate, not a diagnosis. It was trained on {block['trained_on']}. "
            f"Limitations: {block['limitations']} Please discuss the result with a doctor.")


def run_model(entry: dict, req: ChatRequest, inputs: dict, owner_id: int | None = None) -> list[dict]:
    pred = _predict(entry, req, inputs, owner_id)
    if isinstance(pred, list):
        return pred
    block = T.model_result_block(entry, pred)
    return [block, _text(explain(block))]


def tool_loop(req: ChatRequest, candidates: list[dict], owner_id: int | None = None) -> list[dict]:
    by_tool = {T.tool_name(m): m for m in candidates}
    by_id = {m["id"]: m for m in candidates}
    tool_defs = [T.model_tool(m) for m in candidates] + T.FIXED_TOOLS
    messages = [{"role": "system", "content": _system(req, TOOLS)}, *_history(req),
                {"role": "user", "content": req.message}]
    if get_settings().max_tool_calls < 1:
        return ask_for_inputs(candidates[0], req)
    msg = chat_completion(messages, tool_defs)
    if msg is None:
        return ask_for_inputs(candidates[0], req)
    calls = msg.get("tool_calls") or []
    if not calls:
        return [_text(msg.get("content") or "Could you tell me a bit more?")]
    call = calls[0]
    name = call["function"]["name"]
    try:
        args = json.loads(call["function"].get("arguments") or "{}")
    except json.JSONDecodeError:
        args = {}
    if name in ("request_user_input", "request_image"):
        entry = by_id.get(args.get("model_id")) or candidates[0]
        if T.is_image_model(entry):
            return [_text(msg.get("content") or f"Please upload an image for the {T.model_name(entry)} check."),
                    T.upload_request_block(entry)]
        return ask_for_inputs(entry, req, args.get("reason") or msg.get("content"))
    entry = by_tool.get(name)
    if entry is None:
        return [_text(msg.get("content") or "Could you tell me a bit more?")]
    if T.is_image_model(entry) and not req.image_id:
        return ask_for_inputs(entry, req, msg.get("content"))
    pred = _predict(entry, req, {k: v for k, v in args.items() if v not in (None, "")}, owner_id)
    if isinstance(pred, list):
        return pred
    block = T.model_result_block(entry, pred)
    return [block, _text(explain(block))]
