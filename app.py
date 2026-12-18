"""CareConnect AI - Intelligent Patient Triage and Emergency Alert Platform."""

from datetime import datetime, timezone
from email.message import EmailMessage
import os
import re
import secrets
import smtplib
import uuid

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from flask import Flask, flash, jsonify, redirect, render_template, request, session, url_for


app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or os.urandom(32)

# AWS & Integration Configuration (from environment variables)
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1").strip()
BEDROCK_MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "amazon.nova-micro-v1:0").strip()
LEX_BOT_ID = os.environ.get("LEX_BOT_ID", "").strip()
LEX_BOT_ALIAS_ID = os.environ.get("LEX_BOT_ALIAS_ID", "TSTALIASID").strip()
LEX_LOCALE_ID = os.environ.get("LEX_LOCALE_ID", "en_US").strip()

SMTP_HOST = os.environ.get("SMTP_HOST", "").strip()
SMTP_PORT = int(os.environ.get("SMTP_PORT", "587").strip() or "587")
SMTP_USERNAME = os.environ.get("SMTP_USERNAME", "").strip()
SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD", "").strip()
SMTP_FROM_EMAIL = os.environ.get("SMTP_FROM_EMAIL", "").strip() or SMTP_USERNAME
STAFF_ALERT_EMAIL = os.environ.get("STAFF_ALERT_EMAIL", "").strip()

MAX_MESSAGE_LENGTH = 1000
MAX_STORED_SESSIONS = 100

# In-memory store for multi-turn conversation history and triage logs
TRIAGE_SESSIONS = {}

# Predefined clinical categories and symptom rules ordered from highest to lowest severity
CLINICAL_RULES = [
    {
        "category": "Cardiac / Possible Heart Attack",
        "severity": "CRITICAL",
        "escalate": True,
        "keywords": [
            "chest pain",
            "chest tightness",
            "chest pressure",
            "crushing chest",
            "heart attack",
            "pain radiating to arm",
            "left arm pain",
            "jaw pain with chest",
            "severe palpitations",
        ],
        "regex_patterns": [
            r"\bchest\b.*\b(pain|tight|pressure|heavy|squeez|burn)\b",
            r"\b(pain|tight|pressure|heavy|squeez)\b.*\bchest\b",
        ],
    },
    {
        "category": "Stroke / Neurological Emergency",
        "severity": "CRITICAL",
        "escalate": True,
        "keywords": [
            "stroke",
            "face drooping",
            "facial droop",
            "arm weakness",
            "numbness on one side",
            "one side numb",
            "slurred speech",
            "cannot speak",
            "sudden confusion",
            "sudden severe headache",
            "worst headache",
            "loss of balance",
            "sudden vision loss",
        ],
        "regex_patterns": [
            r"\b(face|mouth)\b.*\bdroop",
            r"\bslur\w*\b.*\bspeech\b",
            r"\bnumb\w*\b.*\b(one side|left side|right side|arm|face)\b",
        ],
    },
    {
        "category": "Respiratory / Breathing Difficulty",
        "severity": "CRITICAL",
        "escalate": True,
        "keywords": [
            "cannot breathe",
            "difficulty breathing",
            "trouble breathing",
            "shortness of breath",
            "hard to breathe",
            "gasping for air",
            "choking",
            "blue lips",
            "severe wheezing",
            "asthma attack",
        ],
        "regex_patterns": [
            r"\b(cannot|cant|hard|trouble|difficulty|struggling)\b.*\bbreath\w*\b",
            r"\bbreath\w*\b.*\b(hard|difficult|impossible|shallow)\b",
        ],
    },
    {
        "category": "Severe Injury / Bleeding / Trauma",
        "severity": "CRITICAL",
        "escalate": True,
        "keywords": [
            "severe bleeding",
            "heavy bleeding",
            "uncontrolled bleeding",
            "head injury",
            "unconscious",
            "passed out",
            "unresponsive",
            "seizure",
            "convulsion",
            "severe burn",
            "broken bone",
            "compound fracture",
            "car accident",
            "anaphylaxis",
            "throat swelling",
        ],
        "regex_patterns": [
            r"\b(severe|heavy|uncontrolled|a lot of)\b.*\bbleed\w*\b",
            r"\bbleed\w*\b.*\b(not stop|won t stop|cannot stop|heavily)\b",
        ],
    },
    {
        "category": "Urgent Non-Life-Threatening Condition",
        "severity": "URGENT",
        "escalate": False,
        "keywords": [
            "high fever",
            "persistent vomiting",
            "cannot keep fluids",
            "dehydration",
            "migraine",
            "severe abdominal pain",
            "stomach pain",
            "ear pain",
            "dizziness",
            "vertigo",
            "sprain",
            "swollen ankle",
            "skin infection",
            "burning urination",
            "worsening cough",
        ],
        "regex_patterns": [
            r"\bfever\b.*\b(102|103|104|high)\b",
            r"\bvomit\w*\b.*\b(all day|persistent|multiple|hours)\b",
        ],
    },
    {
        "category": "Mild / Routine Symptoms",
        "severity": "ROUTINE",
        "escalate": False,
        "keywords": [
            "mild headache",
            "headache",
            "runny nose",
            "stuffy nose",
            "sore throat",
            "mild cough",
            "cough",
            "sneezing",
            "fatigue",
            "tired",
            "common cold",
            "cold",
            "allergy",
            "allergies",
            "minor cut",
            "scrape",
            "mild fever",
            "low fever",
        ],
        "regex_patterns": [],
    },
]

ABBREVIATIONS = {
    "can't": "cannot",
    "cant": "cannot",
    "won't": "will not",
    "wont": "will not",
    "couldn't": "could not",
    "i'm": "i am",
    "sob": "shortness of breath",
    "bp": "blood pressure",
    "hr": "heart rate",
}

SEVERITY_RANK = {
    "UNCLEAR": 0,
    "ROUTINE": 1,
    "URGENT": 2,
    "CRITICAL": 3,
}


def utc_now_str():
    """Return formatted UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def normalize_text(text):
    """Normalize patient symptom text for rule-based NLP matching."""
    cleaned = text.lower().strip()
    for short_form, expanded in ABBREVIATIONS.items():
        cleaned = re.sub(rf"\b{re.escape(short_form)}\b", expanded, cleaned)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def analyze_symptoms(text):
    """Classify symptom severity and clinical category using rule-based NLP."""
    normalized = normalize_text(text)
    if not normalized:
        return {
            "severity": "UNCLEAR",
            "category": "Insufficient Symptom Details",
            "matched_symptoms": [],
            "normalized_text": "",
            "escalate": False,
        }

    all_matches = []
    highest_severity = "UNCLEAR"
    primary_category = "General / Unspecified Symptoms"
    escalate = False

    for rule in CLINICAL_RULES:
        rule_hits = []
        for keyword in rule["keywords"]:
            if re.search(rf"\b{re.escape(keyword)}\b", normalized):
                rule_hits.append(keyword)

        for pattern in rule["regex_patterns"]:
            match = re.search(pattern, normalized)
            if match:
                phrase = match.group(0).strip()
                if phrase not in rule_hits:
                    rule_hits.append(phrase)

        if rule_hits:
            for item in rule_hits:
                if item not in all_matches:
                    all_matches.append(item)

            if SEVERITY_RANK[rule["severity"]] > SEVERITY_RANK[highest_severity]:
                highest_severity = rule["severity"]
                primary_category = rule["category"]
                escalate = rule["escalate"]

    return {
        "severity": highest_severity,
        "category": primary_category,
        "matched_symptoms": all_matches,
        "normalized_text": normalized,
        "escalate": escalate,
    }


def call_lex_v2(session_id, text):
    """Send patient input to Amazon Lex v2 for intent and slot recognition."""
    if not LEX_BOT_ID:
        return {
            "status": "Not Configured",
            "intent": "Rule-Based Fallback",
            "slots": {},
            "messages": [],
            "error": "LEX_BOT_ID is not set.",
        }

    try:
        client = boto3.client("lexv2-runtime", region_name=AWS_REGION)
        response = client.recognize_text(
            botId=LEX_BOT_ID,
            botAliasId=LEX_BOT_ALIAS_ID,
            localeId=LEX_LOCALE_ID,
            sessionId=session_id,
            text=text,
        )
        session_state = response.get("sessionState", {})
        intent_data = session_state.get("intent", {})
        intent_name = intent_data.get("name", "Unknown")

        slots = {}
        for slot_name, slot_val in (intent_data.get("slots") or {}).items():
            if slot_val and isinstance(slot_val, dict):
                value_obj = slot_val.get("value") or {}
                slots[slot_name] = value_obj.get("interpretedValue") or value_obj.get("originalValue", "")

        lex_messages = [
            msg.get("content", "")
            for msg in response.get("messages", [])
            if msg.get("content")
        ]
        return {
            "status": "Connected",
            "intent": intent_name,
            "slots": slots,
            "messages": lex_messages,
            "error": "",
        }
    except (ClientError, BotoCoreError, Exception) as exc:
        return {
            "status": "Fallback",
            "intent": "Rule-Based Fallback",
            "slots": {},
            "messages": [],
            "error": str(exc),
        }


def generate_fallback_guidance(analysis, lex_result):
    """Return predefined clinical fallback guidance when Bedrock is unavailable."""
    severity = analysis["severity"]
    category = analysis["category"]
    symptoms = ", ".join(analysis["matched_symptoms"]) if analysis["matched_symptoms"] else "reported symptoms"

    if severity == "CRITICAL":
        return (
            f"EMERGENCY ALERT ({category}): Based on your description ({symptoms}), "
            "you may be experiencing a life-threatening medical emergency. "
            "Please call 911 (or your local emergency number) immediately or go to the nearest emergency room. "
            "Do not drive yourself. Stay calm, sit or lie in a safe position, and have someone stay with you. "
            "Medical staff have been flagged for urgent triage follow-up."
        )
    if severity == "URGENT":
        return (
            f"URGENT TRIAGE GUIDANCE ({category}): Your reported symptoms ({symptoms}) "
            "warrant prompt medical evaluation today at an urgent care clinic or by a healthcare provider. "
            "Stay hydrated, monitor your temperature and pain level, and seek emergency care immediately "
            "if you develop chest pain, trouble breathing, confusion, or severe weakness."
        )
    if severity == "ROUTINE":
        return (
            f"ROUTINE CARE GUIDANCE ({category}): Your symptoms ({symptoms}) appear mild. "
            "Rest, stay well hydrated, and monitor your symptoms over the next 24 to 48 hours. "
            "Schedule a routine primary care visit or telehealth checkup if symptoms persist or worsen. "
            "Disclaimer: This triage guidance is informational and does not replace a licensed clinician."
        )

    lex_hint = ""
    if lex_result.get("messages"):
        lex_hint = f" ({lex_result['messages'][0]})"
    return (
        "Thank you for sharing your information. Please describe your main symptoms in detail—"
        "for example, how long they have lasted, their severity, and whether you have chest pain, "
        f"shortness of breath, fever, or bleeding.{lex_hint}"
    )


def build_bedrock_messages(history, current_message, analysis, lex_result):
    """Build alternating user/assistant messages formatted for Bedrock Converse API."""
    messages = []
    recent_history = history[-6:]

    for turn in recent_history:
        role = "user" if turn["role"] == "user" else "assistant"
        text_content = turn["text"].strip()
        if not text_content:
            continue
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"][0]["text"] += f"\n{text_content}"
        else:
            messages.append({"role": role, "content": [{"text": text_content}]})

    triage_context = (
        f"Patient message: {current_message}\n"
        f"[Internal Triage Analysis] Severity: {analysis['severity']}, "
        f"Category: {analysis['category']}, "
        f"Matched terms: {', '.join(analysis['matched_symptoms']) or 'none'}, "
        f"Lex Intent: {lex_result.get('intent', 'N/A')}."
    )

    while messages and messages[0]["role"] != "user":
        messages.pop(0)

    if messages and messages[-1]["role"] == "user":
        messages[-1]["content"][0]["text"] += f"\n\n{triage_context}"
    else:
        messages.append({"role": "user", "content": [{"text": triage_context}]})

    return messages


def call_bedrock_guidance(patient_info, history, user_message, analysis, lex_result):
    """Generate contextual medical triage guidance using Amazon Bedrock Converse API."""
    if not BEDROCK_MODEL_ID:
        return generate_fallback_guidance(analysis, lex_result), "Fallback (Predefined)", "BEDROCK_MODEL_ID not set."

    system_prompt = (
        "You are CareConnect AI, a calm, empathetic clinical triage assistant. "
        "Provide clear, concise, beginner-friendly triage guidance based on the patient's symptoms "
        "and the internal NLP severity classification. "
        "If severity is CRITICAL, instruct the patient immediately at the top to call 911 or seek "
        "emergency care right away. Never invent a definitive medical diagnosis, never prescribe "
        "medications, and include one brief medical disclaimer sentence. Keep responses under 140 words. "
        f"Patient info: Name={patient_info.get('name') or 'Guest'}, Age={patient_info.get('age') or 'Not provided'}."
    )

    conversation = build_bedrock_messages(history, user_message, analysis, lex_result)

    try:
        client = boto3.client("bedrock-runtime", region_name=AWS_REGION)
        response = client.converse(
            modelId=BEDROCK_MODEL_ID,
            system=[{"text": system_prompt}],
            messages=conversation,
            inferenceConfig={"maxTokens": 250, "temperature": 0.3},
        )
        content_blocks = response.get("output", {}).get("message", {}).get("content", [])
        reply_text = "\n".join(
            block.get("text", "").strip() for block in content_blocks if block.get("text")
        ).strip()

        if not reply_text:
            return (
                generate_fallback_guidance(analysis, lex_result),
                "Fallback (Predefined)",
                "Empty Bedrock response.",
            )
        return reply_text, f"Amazon Bedrock ({BEDROCK_MODEL_ID})", ""
    except (ClientError, BotoCoreError, Exception) as exc:
        return (
            generate_fallback_guidance(analysis, lex_result),
            "Fallback (Predefined)",
            str(exc),
        )


def send_emergency_alert(patient_info, user_message, analysis, session_id):
    """Send an automated emergency alert email to medical staff via SMTP."""
    if not (SMTP_HOST and SMTP_USERNAME and SMTP_PASSWORD and STAFF_ALERT_EMAIL):
        return {
            "sent": False,
            "status": "Not Configured",
            "detail": "Set SMTP_HOST, SMTP_USERNAME, SMTP_PASSWORD, and STAFF_ALERT_EMAIL to send live alerts.",
        }

    msg = EmailMessage()
    msg["Subject"] = f"[CRITICAL TRIAGE ALERT] {analysis['category']} Detected"
    msg["From"] = SMTP_FROM_EMAIL
    msg["To"] = STAFF_ALERT_EMAIL

    body = (
        "CareConnect AI Automated Emergency Alert\n"
        "========================================\n"
        f"Timestamp      : {utc_now_str()}\n"
        f"Session ID     : {session_id}\n"
        f"Patient Name   : {patient_info.get('name') or 'Anonymous Patient'}\n"
        f"Patient Age    : {patient_info.get('age') or 'Not Provided'}\n"
        f"Severity       : {analysis['severity']}\n"
        f"Category       : {analysis['category']}\n"
        f"Matched Terms  : {', '.join(analysis['matched_symptoms']) or 'N/A'}\n\n"
        "Patient Statement:\n"
        f"{user_message}\n\n"
        "Action Required: Please review and initiate immediate emergency escalation.\n"
    )
    msg.set_content(body)

    try:
        if SMTP_PORT == 465:
            with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=10) as server:
                server.login(SMTP_USERNAME, SMTP_PASSWORD)
                server.send_message(msg)
        else:
            with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=10) as server:
                server.ehlo()
                server.starttls()
                server.ehlo()
                server.login(SMTP_USERNAME, SMTP_PASSWORD)
                server.send_message(msg)

        return {
            "sent": True,
            "status": "Sent",
            "detail": f"Emergency alert sent to {STAFF_ALERT_EMAIL}.",
        }
    except Exception as exc:
        return {
            "sent": False,
            "status": "Failed",
            "detail": f"SMTP error: {exc}",
        }


def get_or_create_csrf_token():
    """Return a per-browser CSRF token stored in the Flask session."""
    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_hex(16)
    return session["csrf_token"]


def validate_csrf():
    """Verify submitted CSRF token matches the Flask session token."""
    form_token = request.form.get("csrf_token", "")
    session_token = session.get("csrf_token", "")
    return bool(form_token and session_token and secrets.compare_digest(form_token, session_token))


def get_current_triage_session():
    """Retrieve or initialize the active triage conversation record."""
    session_id = session.get("triage_session_id")
    if not session_id or session_id not in TRIAGE_SESSIONS:
        if len(TRIAGE_SESSIONS) >= MAX_STORED_SESSIONS:
            oldest_key = next(iter(TRIAGE_SESSIONS))
            del TRIAGE_SESSIONS[oldest_key]

        session_id = str(uuid.uuid4())[:8]
        session["triage_session_id"] = session_id
        TRIAGE_SESSIONS[session_id] = {
            "session_id": session_id,
            "created_at": utc_now_str(),
            "patient_name": "",
            "patient_age": "",
            "highest_severity": "UNCLEAR",
            "alerts_sent": 0,
            "alert_logs": [],
            "messages": [],
        }
    return TRIAGE_SESSIONS[session_id]


def get_integration_status():
    """Summarize service configuration status without revealing secrets."""
    return {
        "aws_region": AWS_REGION,
        "lex_configured": bool(LEX_BOT_ID),
        "lex_bot_id": LEX_BOT_ID or "Not Set (Fallback Active)",
        "bedrock_model": BEDROCK_MODEL_ID or "Not Set",
        "smtp_configured": bool(SMTP_HOST and SMTP_USERNAME and SMTP_PASSWORD and STAFF_ALERT_EMAIL),
        "staff_email": STAFF_ALERT_EMAIL or "Not Set",
    }


def run_classifier_self_tests():
    """Run built-in unit tests on the rule-based NLP triage classifier."""
    test_cases = [
        ("Critical Cardiac", "I have crushing chest pain and left arm pain", "CRITICAL", True),
        ("Critical Stroke", "My father has face drooping and slurred speech", "CRITICAL", True),
        ("Critical Respiratory", "I can't breathe and have severe shortness of breath", "CRITICAL", True),
        ("Critical Trauma", "There is heavy bleeding from a deep head injury", "CRITICAL", True),
        ("Urgent Condition", "I have a high fever and persistent vomiting", "URGENT", False),
        ("Routine Condition", "Mild headache and runny nose since morning", "ROUTINE", False),
        ("Empty Input", "   ", "UNCLEAR", False),
    ]

    results = []
    for name, sample_input, expected_severity, expected_escalate in test_cases:
        output = analyze_symptoms(sample_input)
        passed = (
            output["severity"] == expected_severity
            and output["escalate"] == expected_escalate
        )
        results.append(
            {
                "name": name,
                "input": sample_input.strip() or "(empty string)",
                "expected": expected_severity,
                "actual": output["severity"],
                "category": output["category"],
                "matched": ", ".join(output["matched_symptoms"]) or "none",
                "passed": passed,
            }
        )
    return results


@app.route("/", methods=["GET"])
def index():
    """Render the main conversational patient triage interface."""
    triage = get_current_triage_session()
    return render_template(
        "index.html",
        triage=triage,
        status=get_integration_status(),
        csrf_token=get_or_create_csrf_token(),
    )


@app.route("/chat", methods=["POST"])
def chat():
    """Process a patient symptom message through NLP, Lex v2, Bedrock, and SMTP alert."""
    if not validate_csrf():
        flash("Invalid security token. Please refresh and try again.", "error")
        return redirect(url_for("index"))

    triage = get_current_triage_session()

    patient_name = request.form.get("patient_name", "").strip()[:60]
    patient_age_raw = request.form.get("patient_age", "").strip()
    user_message = request.form.get("message", "").strip()

    if patient_name:
        triage["patient_name"] = patient_name

    if patient_age_raw:
        if not patient_age_raw.isdigit() or not (0 <= int(patient_age_raw) <= 120):
            flash("Patient age must be a whole number between 0 and 120.", "error")
            return redirect(url_for("index"))
        triage["patient_age"] = patient_age_raw

    if not user_message:
        flash("Please enter your symptoms before submitting.", "error")
        return redirect(url_for("index"))

    if len(user_message) > MAX_MESSAGE_LENGTH:
        flash(f"Message must be {MAX_MESSAGE_LENGTH} characters or fewer.", "error")
        return redirect(url_for("index"))

    patient_info = {
        "name": triage["patient_name"],
        "age": triage["patient_age"],
    }

    # 1. Rule-based NLP symptom classification
    analysis = analyze_symptoms(user_message)

    # 2. Amazon Lex v2 conversational intent detection (with fallback)
    lex_result = call_lex_v2(triage["session_id"], user_message)

    # 3. Amazon Bedrock contextual guidance (with predefined fallback)
    ai_reply, ai_source, ai_error = call_bedrock_guidance(
        patient_info=patient_info,
        history=triage["messages"],
        user_message=user_message,
        analysis=analysis,
        lex_result=lex_result,
    )

    # 4. Automated SMTP alert if critical emergency detected
    alert_status = None
    if analysis["escalate"]:
        alert_status = send_emergency_alert(
            patient_info=patient_info,
            user_message=user_message,
            analysis=analysis,
            session_id=triage["session_id"],
        )
        triage["alert_logs"].append(
            {
                "timestamp": utc_now_str(),
                "category": analysis["category"],
                "status": alert_status["status"],
                "detail": alert_status["detail"],
            }
        )
        if alert_status["sent"]:
            triage["alerts_sent"] += 1

    if SEVERITY_RANK[analysis["severity"]] > SEVERITY_RANK[triage["highest_severity"]]:
        triage["highest_severity"] = analysis["severity"]

    now_ts = utc_now_str()
    triage["messages"].append(
        {
            "role": "user",
            "text": user_message,
            "timestamp": now_ts,
        }
    )
    triage["messages"].append(
        {
            "role": "assistant",
            "text": ai_reply,
            "timestamp": now_ts,
            "analysis": analysis,
            "lex": lex_result,
            "ai_source": ai_source,
            "ai_error": ai_error,
            "alert_status": alert_status,
        }
    )

    return redirect(url_for("index"))


@app.route("/new-session", methods=["POST"])
def new_session():
    """Start a fresh patient triage conversation session."""
    if not validate_csrf():
        flash("Invalid security token. Please refresh and try again.", "error")
        return redirect(url_for("index"))

    session.pop("triage_session_id", None)
    get_current_triage_session()
    flash("Started a new triage session.", "info")
    return redirect(url_for("index"))


@app.route("/dashboard", methods=["GET"])
def dashboard():
    """Render the triage session log and system evaluation dashboard."""
    sessions_list = list(reversed(list(TRIAGE_SESSIONS.values())))
    return render_template(
        "dashboard.html",
        sessions=sessions_list,
        status=get_integration_status(),
        test_results=None,
        csrf_token=get_or_create_csrf_token(),
    )


@app.route("/run-tests", methods=["POST"])
def run_tests():
    """Execute built-in NLP classifier evaluation tests from the dashboard."""
    if not validate_csrf():
        flash("Invalid security token. Please refresh and try again.", "error")
        return redirect(url_for("dashboard"))

    sessions_list = list(reversed(list(TRIAGE_SESSIONS.values())))
    test_results = run_classifier_self_tests()
    return render_template(
        "dashboard.html",
        sessions=sessions_list,
        status=get_integration_status(),
        test_results=test_results,
        csrf_token=get_or_create_csrf_token(),
    )


@app.route("/health", methods=["GET"])
def health():
    """Simple health check endpoint for monitoring."""
    return jsonify({"status": "ok", **get_integration_status()})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    app.run(host="0.0.0.0", port=port, debug=False)
