"""
Flask Web Server & Intelligent AI Agent API for Student Performance Prediction (BTAM531).
Serves Student.html and provides live Python endpoints for ML prediction,
counterfactual what-if simulation, goal-based planning, and conversational AI reasoning.
"""

from __future__ import annotations

from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory

from agent import IntelligentAcademicAgent
from train_model import train_and_evaluate

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__, static_folder=str(BASE_DIR))
MODEL, MODEL_METRICS = train_and_evaluate()
AGENT = IntelligentAcademicAgent(MODEL, MODEL_METRICS)


@app.get("/")
def index():
    return send_from_directory(BASE_DIR, "Student.html")


@app.get("/Student.html")
def student_html():
    return send_from_directory(BASE_DIR, "Student.html")


@app.get("/api/model/info")
def api_model_info():
    return jsonify({"ok": True, "metrics": MODEL_METRICS, "peas": AGENT.PEAS_SPEC})


@app.get("/api/agent/history")
def api_agent_history():
    session_id = str(request.args.get("session_id", "default"))
    return jsonify({"ok": True, "history": AGENT.memory.get_history(session_id, limit=8)})


@app.get("/api/project-files")
def api_project_files():
    names = ["app.py", "train_model.py", "agent.py", "requirements.txt", "README.md", "PROJECT_REPORT.md", "students.csv"]
    out = {}
    for fname in names:
        fpath = BASE_DIR / fname
        if fpath.exists():
            content = fpath.read_text(encoding="utf-8")
            if fname == "students.csv":
                lines = content.splitlines()
                if len(lines) > 41:
                    content = "\n".join(lines[:41]) + f"\n... ({len(lines) - 1} total rows in students.csv)"
            out[fname] = content
    return jsonify({"ok": True, "files": out})


@app.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True) or {}
    try:
        result = AGENT.assess(
            payload.get("features", payload),
            student_name=str(payload.get("student_name", "Student")),
            student_id=str(payload.get("student_id", "")),
            session_id=str(payload.get("session_id", "default")),
        )
        return jsonify({"ok": True, "result": result})
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.post("/api/goal")
def api_goal():
    payload = request.get_json(silent=True) or {}
    try:
        features = AGENT.perceive(payload.get("features", payload))
        target = float(payload.get("target_marks", 85))
        plan = AGENT.plan_for_target(features, target)
        return jsonify({"ok": True, "plan": plan})
    except (TypeError, ValueError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.post("/api/agent/chat")
def api_agent_chat():
    payload = request.get_json(silent=True) or {}
    question = str(payload.get("question", "")).strip()
    if len(question) > 300:
        return jsonify({"ok": False, "error": "Please keep your question under 300 characters."}), 400
    try:
        features = payload.get("features")
        reply = AGENT.chat(
            question=question,
            raw_inputs=features if isinstance(features, dict) else None,
            session_id=str(payload.get("session_id", "default")),
        )
        return jsonify({"ok": True, "reply": reply})
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


if __name__ == "__main__":
    print("Starting Académia AI Intelligent Student Performance Server on http://127.0.0.1:8000 ...")
    app.run(host="127.0.0.1", port=8000, debug=False)
