# CareConnect AI – Intelligent Patient Triage and Emergency Alert Platform

A beginner-friendly Python Flask web application that performs real-time conversational patient triage using a custom rule-based NLP engine, Amazon Lex v2, Amazon Bedrock, and automated SMTP emergency email alerts.

## Project Structure

```text
CareConnectAI/
├── templates/
│   ├── index.html
│   └── dashboard.html
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Key Features

- **Conversational Triage Chatbot (`/`):** Multi-turn symptom intake chat with optional patient name and age, quick-test symptom buttons, and session history.
- **Custom Rule-Based NLP Engine:** Normalizes patient text and classifies symptoms into `CRITICAL`, `URGENT`, `ROUTINE`, or `UNCLEAR` across cardiac, stroke, respiratory, trauma, urgent, and routine categories.
- **Amazon Lex v2 Integration:** Calls `lexv2-runtime` `recognize_text` for intent and slot recognition, falling back cleanly if unconfigured or unavailable.
- **Amazon Bedrock Integration:** Calls `bedrock-runtime` `converse` (default `amazon.nova-micro-v1:0`) to generate empathetic, contextual triage guidance, with predefined clinical fallback guidance when Bedrock is unavailable.
- **Automated Emergency SMTP Alerts:** Automatically emails medical staff when `CRITICAL` symptoms are detected.
- **Staff Dashboard & Evaluation (`/dashboard`):** Displays active triage sessions, emergency alert logs, integration status, and one-click automated classifier evaluation tests.

## Environment Variables

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `FLASK_SECRET_KEY` | Recommended | Random per start | Secret key for Flask session cookies |
| `AWS_REGION` | No | `us-east-1` | AWS region for Lex v2 and Bedrock |
| `BEDROCK_MODEL_ID` | No | `amazon.nova-micro-v1:0` | Bedrock model ID for guidance generation |
| `LEX_BOT_ID` | Optional | `""` | 10-character Amazon Lex v2 Bot ID |
| `LEX_BOT_ALIAS_ID` | Optional | `TSTALIASID` | Amazon Lex v2 Bot Alias ID |
| `LEX_LOCALE_ID` | No | `en_US` | Amazon Lex v2 locale |
| `SMTP_HOST` | Optional | `""` | SMTP server hostname (e.g., `smtp.gmail.com`) |
| `SMTP_PORT` | Optional | `587` | SMTP port (`587` for STARTTLS, `465` for SSL) |
| `SMTP_USERNAME` | Optional | `""` | SMTP login username |
| `SMTP_PASSWORD` | Optional | `""` | SMTP app password or credential |
| `SMTP_FROM_EMAIL` | Optional | `SMTP_USERNAME` | Sender email address |
| `STAFF_ALERT_EMAIL` | Optional | `""` | Medical staff email receiving emergency alerts |

## Local / EC2 Setup & Run Commands

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

export FLASK_SECRET_KEY="replace-with-a-long-random-secret"
export AWS_REGION="us-east-1"
export BEDROCK_MODEL_ID="amazon.nova-micro-v1:0"
export LEX_BOT_ID="YOUR_LEX_BOT_ID"
export LEX_BOT_ALIAS_ID="TSTALIASID"
export SMTP_HOST="smtp.gmail.com"
export SMTP_PORT="587"
export SMTP_USERNAME="your-sender@gmail.com"
export SMTP_PASSWORD="your-16-char-app-password"
export STAFF_ALERT_EMAIL="your-staff-alert@gmail.com"

gunicorn --workers 1 --threads 4 --bind 0.0.0.0:8000 app:app
```

> **Note:** Run Gunicorn with `--workers 1 --threads 4` because multi-turn session history is stored in-memory (`TRIAGE_SESSIONS`) for simplicity in this student lab. Open `http://<EC2_PUBLIC_IP>:8000` in your browser. Use synthetic test data only over HTTP; production healthcare workloads require HTTPS, HIPAA-eligible controls, and persistent storage.
