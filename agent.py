"""
Intelligent Academic AI Agent (Russell & Norvig PEAS + Utility/Goal-Based + Learning Agent).

Agent Loop:
  1. Perceive (Sensors)   -> Validate & ingest 8 academic/study indicators + target goal.
  2. Belief & Memory (DB) -> Persist observations & past predictions in SQLite (academic_agent.db).
  3. Utility Evaluation   -> Compute multi-objective utility U(s) balancing score, eligibility & effort.
  4. Deliberate & Plan    -> Best-first counterfactual search over the Agent's Action Space.
  5. Act (Actuators)      -> Execute autonomous outputs: study schedule, risk escalation alerts, memory log.
  6. Learn / Adapt        -> Compare current cycle vs. prior belief state to measure progress & adapt.
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from train_model import (
    FEATURE_BOUNDS,
    FEATURE_LABELS,
    HybridMLPredictor,
    clamp,
)

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "academic_agent.db"


def classify_performance(score: float) -> str:
    if score >= 85:
        return "Excellent"
    if score >= 70:
        return "Good"
    if score >= 50:
        return "Average"
    return "Poor"


def habit_label(score: float) -> str:
    if score >= 90:
        return "Active Recall & Timed Practice"
    if score >= 80:
        return "Consistent Daily Review"
    if score >= 65:
        return "Group Study & Structured Notes"
    if score >= 40:
        return "Last-Minute Exam Cramming"
    return "Irregular / Unplanned Study"


class AgentMemoryDB:
    """SQLite-backed episodic & belief memory for the Intelligent Academic Agent."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_cycles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    student_name TEXT NOT NULL,
                    student_id TEXT,
                    features_json TEXT NOT NULL,
                    predicted_marks REAL NOT NULL,
                    utility_score REAL NOT NULL,
                    risk_level TEXT NOT NULL,
                    top_action TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def record_cycle(
        self,
        session_id: str,
        student_name: str,
        student_id: str,
        features: Dict[str, float],
        predicted_marks: float,
        utility_score: float,
        risk_level: str,
        top_action: str,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO agent_cycles (
                    session_id, student_name, student_id, features_json,
                    predicted_marks, utility_score, risk_level, top_action, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    student_name,
                    student_id,
                    json.dumps(features),
                    predicted_marks,
                    utility_score,
                    risk_level,
                    top_action,
                    datetime.now().isoformat(timespec="seconds"),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def get_history(self, session_id: str, limit: int = 5) -> List[Dict[str, object]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, student_name, student_id, predicted_marks, utility_score,
                       risk_level, top_action, created_at
                FROM agent_cycles
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]


class IntelligentAcademicAgent:
    """
    Autonomous Utility-Based & Goal-Based Intelligent Agent with Persistent Memory.
    Uses HybridMLPredictor as its internal world model for counterfactual reasoning.
    """

    PEAS_SPEC = {
        "Performance_Measure": "Predicted final score accuracy, utility U(s), attendance eligibility (>=75%), and goal achievement",
        "Environment": "Academic records, IA-1/IA-2 & semester marks, attendance logs, and student study habits",
        "Actuators": "Autonomous weekly study timetable generator, risk escalation alerts, target-path planner, and DB memory logger",
        "Sensors": "8 academic & behavioral student indicators, target goal inputs, and natural-language user queries",
    }

    def __init__(self, model: HybridMLPredictor, model_metrics: Dict[str, object]) -> None:
        self.model = model
        self.metrics = model_metrics
        self.memory = AgentMemoryDB()
        self.sessions: Dict[str, Dict[str, object]] = {}

    def perceive(self, raw_inputs: Dict[str, object]) -> Dict[str, float]:
        """Sensor step: validate and normalize all 8 student academic & study indicators."""
        clean: Dict[str, float] = {}
        for key, (low, high) in FEATURE_BOUNDS.items():
            if key not in raw_inputs:
                raise ValueError(f"Missing required input: {key}")
            try:
                val = float(raw_inputs[key])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid numeric value for {key}") from exc
            if not (low <= val <= high):
                raise ValueError(f"{FEATURE_LABELS[key]} must be between {low} and {high}.")
            clean[key] = val
        return clean

    def evaluate_utility(self, features: Dict[str, float], predicted_score: float) -> float:
        """
        Utility function U(s) in [0, 100]:
        Rewards expected academic score, penalizes attendance below 75% eligibility,
        and rewards sustainable study habit balance.
        """
        attendance_penalty = max(0.0, 75.0 - features["attendance"]) * 0.45
        habit_bonus = (features["learning_habit_score"] - 50.0) * 0.08
        overload_penalty = max(0.0, features["study_hours"] - 8.5) * 2.0
        utility = predicted_score - attendance_penalty + habit_bonus - overload_penalty
        return round(clamp(utility, 0.0, 100.0), 1)

    def evaluate_risk(self, features: Dict[str, float], predicted_score: float) -> Tuple[str, List[str]]:
        reasons: List[str] = []
        if features["attendance"] < 75:
            reasons.append("attendance below 75%")
        if features["study_hours"] < 3.0:
            reasons.append("low daily study hours (< 3 hrs)")
        if features["assignment_completion"] < 70:
            reasons.append("incomplete assignments (< 70%)")
        if features["internal_marks"] < 60:
            reasons.append("low internal exam marks (< 60)")
        if features["participation"] < 60:
            reasons.append("low class participation (< 60%)")
        if features["learning_habit_score"] < 55:
            reasons.append("ineffective study habits")

        if predicted_score < 50 or features["attendance"] < 60 or features["internal_marks"] < 40:
            risk = "High"
        elif (
            predicted_score < 65
            or features["attendance"] < 75
            or features["assignment_completion"] < 60
            or features["learning_habit_score"] < 50
        ):
            risk = "Moderate"
        else:
            risk = "Low"

        if not reasons:
            reasons.append("no critical input gaps")
        return risk, reasons

    def simulate_interventions(
        self, features: Dict[str, float], base_score: Optional[float] = None
    ) -> List[Dict[str, object]]:
        """
        Counterfactual World-Model Search:
        Tests each action in the agent's action space via model.predict_one(...)
        and ranks actions by Utility & Expected Mark Gain (+delta).
        """
        current_score = base_score if base_score is not None else self.model.predict_one(features)
        current_util = self.evaluate_utility(features, current_score)
        candidates = [
            (
                "RaiseAttendance",
                "attendance",
                max(features["attendance"], 88.0),
                "Raise attendance to 88%: attend core lectures consistently and review missed class notes.",
            ),
            (
                "OptimizeStudyBlock",
                "study_hours",
                clamp(max(features["study_hours"] + 1.5, 4.0), 0.0, 8.0),
                "Adopt a structured daily study block (target ~{target:.1f} hrs/day) with focused intervals.",
            ),
            (
                "ClearPendingAssignments",
                "assignment_completion",
                max(features["assignment_completion"], 92.0),
                "Complete and submit pending coursework to reach 92%+ assignment completion.",
            ),
            (
                "TargetedInternalPrep",
                "internal_marks",
                clamp(features["internal_marks"] + 15.0, 0.0, 96.0),
                "Target +{diff:.0f} marks in upcoming internal assessments using timed past-paper practice.",
            ),
            (
                "BoostClassEngagement",
                "participation",
                max(features["participation"], 85.0),
                "Increase class & lab participation to 85%+ by solving in-class problems and clarifying doubts early.",
            ),
            (
                "AdoptActiveRecall",
                "learning_habit_score",
                95.0,
                "Switch primary study method to Active Recall & Timed Practice (retrieval quizzes over passive rereading).",
            ),
        ]

        actions: List[Dict[str, object]] = []
        for action_name, key, target_val, template in candidates:
            if target_val <= features[key] + 0.4:
                continue
            sim = dict(features)
            sim[key] = target_val
            new_score = self.model.predict_one(sim)
            new_util = self.evaluate_utility(sim, new_score)
            gain = round(new_score - current_score, 1)
            util_gain = round(new_util - current_util, 1)
            if gain > 0 or util_gain > 0:
                msg = template.format(target=target_val, diff=target_val - features[key])
                actions.append(
                    {
                        "action_id": action_name,
                        "lever": key,
                        "label": FEATURE_LABELS[key],
                        "from_value": round(features[key], 1),
                        "to_value": round(target_val, 1),
                        "predicted_gain": gain,
                        "utility_gain": util_gain,
                        "new_predicted_score": new_score,
                        "recommendation": f"{msg} (Est. +{gain:.1f} marks -> {new_score:.1f}/100)",
                    }
                )

        actions.sort(key=lambda item: (item["utility_gain"], item["predicted_gain"]), reverse=True)
        if not actions:
            actions.append(
                {
                    "action_id": "MaintainMastery",
                    "lever": "maintenance",
                    "label": "Peak Performance Maintenance",
                    "from_value": current_score,
                    "to_value": current_score,
                    "predicted_gain": 0.0,
                    "utility_gain": 0.0,
                    "new_predicted_score": current_score,
                    "recommendation": "Your academic & study indicators are already strong; maintain timed mock exams and peer teaching.",
                }
            )
        return actions

    def plan_for_target(self, features: Dict[str, float], target_marks: float) -> Dict[str, object]:
        """Goal-Based Best-First Search across the Agent's Action Space."""
        target_marks = clamp(target_marks, 0.0, 100.0)
        sim = dict(features)
        start_score = self.model.predict_one(sim)
        steps: List[Dict[str, object]] = []

        if start_score >= target_marks:
            return {
                "target_marks": target_marks,
                "start_score": start_score,
                "achieved_score": start_score,
                "reached": True,
                "steps": [],
                "summary": f"Your current profile already predicts {start_score:.1f}/100, meeting your target of {target_marks:.1f}.",
            }

        used = set()
        while len(used) < 6:
            current = self.model.predict_one(sim)
            if current >= target_marks:
                break
            candidates = [
                a for a in self.simulate_interventions(sim, current)
                if a["lever"] not in used and a["predicted_gain"] > 0
            ]
            if not candidates:
                break
            best = candidates[0]
            used.add(best["lever"])
            sim[best["lever"]] = best["to_value"]
            after = self.model.predict_one(sim)
            steps.append(
                {
                    "step": len(steps) + 1,
                    "action_id": best["action_id"],
                    "lever": best["label"],
                    "from": best["from_value"],
                    "to": best["to_value"],
                    "score_after": after,
                    "gain": round(after - current, 1),
                    "action": best["recommendation"],
                }
            )

        final_score = self.model.predict_one(sim)
        reached = final_score >= target_marks
        if reached:
            summary = f"Goal achieved in {len(steps)} step(s): predicted score rises from {start_score:.1f} to {final_score:.1f}/100 (CGPA {final_score/10:.1f})."
        else:
            summary = (
                f"Applying all realistic controllable improvements raises your predicted score from {start_score:.1f} "
                f"to {final_score:.1f}/100 (short of {target_marks:.1f} due to fixed previous-semester baseline)."
            )
        return {
            "target_marks": target_marks,
            "start_score": start_score,
            "achieved_score": final_score,
            "reached": reached,
            "steps": steps,
            "summary": summary,
        }

    def generate_autonomous_actuators(
        self,
        features: Dict[str, float],
        risk: str,
        interventions: List[Dict[str, object]],
        history: List[Dict[str, object]],
    ) -> Dict[str, object]:
        """Actuator step: synthesize a concrete study schedule, alerts, and learning adaptation note."""
        target_hrs = max(3.5, min(6.0, round(features["study_hours"] + (1.5 if features["study_hours"] < 4 else 0.5), 1)))
        top = interventions[0]
        schedule = [
            f"Mon & Wed ({target_hrs:.1f} hrs/day): Active recall + problem sets focused on {top['label']}",
            "Tue & Thu (60 mins): Internal-exam past paper drills & error log review",
            "Friday (45 mins): Assignment completion & faculty doubt-clearing",
            "Weekend (90 mins): Timed mock test & spaced-repetition summary",
        ]
        alerts_triggered: List[str] = []
        if features["attendance"] < 75:
            alerts_triggered.append("ATTENDANCE_ESCALATION: Below 75% minimum threshold — notify mentor & prioritize attendance recovery.")
        if risk == "High":
            alerts_triggered.append("HIGH_RISK_INTERVENTION: Automated faculty mentoring check-in recommended this week.")
        if not alerts_triggered:
            alerts_triggered.append("STATUS_NOMINAL: No critical threshold breaches detected.")

        adaptation_note = "Cycle #1 initialized in SQLite memory (academic_agent.db)."
        if len(history) >= 2:
            prev = history[1]
            curr = history[0]
            delta = round(float(curr["predicted_marks"]) - float(prev["predicted_marks"]), 1)
            sign = "+" if delta >= 0 else ""
            adaptation_note = (
                f"Cycle #{len(history)} adaptive comparison vs. prior belief state: "
                f"{prev['predicted_marks']} -> {curr['predicted_marks']} ({sign}{delta} marks). "
                f"Agent adapted top action to {top['action_id']}."
            )

        return {
            "selected_action": top["action_id"],
            "weekly_schedule": schedule,
            "alerts_triggered": alerts_triggered,
            "adaptation_note": adaptation_note,
        }

    def assess(
        self,
        raw_inputs: Dict[str, object],
        student_name: str = "Student",
        student_id: str = "",
        session_id: str = "default",
    ) -> Dict[str, object]:
        # 1. Perceive
        features = self.perceive(raw_inputs)
        # 2. Predict via ML world model
        score = self.model.predict_one(features)
        utility_score = self.evaluate_utility(features, score)
        expected_cgpa = round(score / 10.0, 2)
        cgpa_delta = round(expected_cgpa - features["previous_cgpa"], 2)
        category = classify_performance(score)
        risk, reasons = self.evaluate_risk(features, score)
        # 3. Deliberate & simulate counterfactuals
        interventions = self.simulate_interventions(features, score)
        top_action = str(interventions[0]["action_id"])

        # 4. Update SQLite belief memory
        cycle_id = self.memory.record_cycle(
            session_id=session_id,
            student_name=student_name.strip() or "Student",
            student_id=student_id.strip(),
            features=features,
            predicted_marks=score,
            utility_score=utility_score,
            risk_level=risk,
            top_action=top_action,
        )
        history = self.memory.get_history(session_id, limit=5)

        # 5. Act (autonomous actuators + learning note)
        actuators = self.generate_autonomous_actuators(features, risk, interventions, history)

        result = {
            "student_name": student_name.strip() or "Student",
            "student_id": student_id.strip(),
            "features": features,
            "predicted_marks": score,
            "utility_score": utility_score,
            "expected_cgpa": round(expected_cgpa, 1),
            "previous_cgpa": features["previous_cgpa"],
            "cgpa_delta": round(cgpa_delta, 1),
            "category": category,
            "risk": risk,
            "risk_reasons": reasons,
            "habit_label": habit_label(features["learning_habit_score"]),
            "interventions": interventions,
            "plan": [item["recommendation"] for item in interventions[:5]],
            "agent_trace": {
                "cycle_id": cycle_id,
                "agent_type": "Utility-Based & Goal-Based Learning Agent (PEAS + SQLite Memory)",
                "peas": self.PEAS_SPEC,
                "utility_score": utility_score,
                "actuators": actuators,
                "recent_cycles": history,
            },
            "model_metrics": {
                "algorithm": self.metrics["algorithm"],
                "mae": self.metrics["mae"],
                "rmse": self.metrics["rmse"],
                "r2": self.metrics["r2"],
                "train_rows": self.metrics["train_rows"],
                "test_rows": self.metrics["test_rows"],
                "feature_importances": self.metrics["feature_importances"],
                "limitations": self.metrics["limitations"],
            },
        }
        self.sessions[session_id] = {
            "last_result": result,
            "history": self.sessions.get(session_id, {}).get("history", []),
        }
        return result

    def _parse_what_if(self, text: str, base_features: Dict[str, float]) -> Optional[Dict[str, float]]:
        lower = text.lower()
        if not any(kw in lower for kw in ("what if", "if i", "suppose", "assume", "simulate")):
            return None
        sim = dict(base_features)
        changed = False
        patterns = [
            (r"attendance[^\d]{0,12}(\d+(?:\.\d+)?)", "attendance"),
            (r"(?:study|hours|hrs)[^\d]{0,12}(\d+(?:\.\d+)?)", "study_hours"),
            (r"assignment[^\d]{0,12}(\d+(?:\.\d+)?)", "assignment_completion"),
            (r"internal[^\d]{0,12}(\d+(?:\.\d+)?)", "internal_marks"),
            (r"participation[^\d]{0,12}(\d+(?:\.\d+)?)", "participation"),
            (r"previous\s*cgpa[^\d]{0,12}(\d+(?:\.\d+)?)", "previous_cgpa"),
        ]
        for pat, key in patterns:
            match = re.search(pat, lower)
            if match:
                low, high = FEATURE_BOUNDS[key]
                sim[key] = clamp(float(match.group(1)), low, high)
                changed = True
        if "active recall" in lower:
            sim["learning_habit_score"] = 95.0
            changed = True
        return sim if changed else None

    def chat(
        self,
        question: str,
        raw_inputs: Optional[Dict[str, object]] = None,
        session_id: str = "default",
    ) -> str:
        """Intelligent conversational reasoning with counterfactual simulation & goal planning."""
        q = (question or "").strip()
        if not q:
            return "Please enter a question about your predicted score, risk, target goal, or study plan."

        if raw_inputs is not None:
            self.assess(raw_inputs, session_id=session_id)

        state = self.sessions.get(session_id)
        if not state or "last_result" not in state:
            return "Run a prediction first so the Intelligent Agent can perceive and reason over your 8 indicators."

        res = state["last_result"]
        f: Dict[str, float] = res["features"]
        score: float = res["predicted_marks"]
        risk: str = res["risk"]
        interventions: List[Dict[str, object]] = res["interventions"]
        lower = q.lower()

        # 1. Live natural-language "what-if" counterfactual simulation
        sim = self._parse_what_if(q, f)
        if sim is not None:
            new_score = self.model.predict_one(sim)
            new_util = self.evaluate_utility(sim, new_score)
            diff = round(new_score - score, 1)
            sign = "+" if diff >= 0 else ""
            reply = (
                f"Simulated What-If Outcome: Predicted score moves from {score:.1f}/100 to "
                f"{new_score:.1f}/100 ({sign}{diff:.1f} marks · Expected CGPA {new_score/10:.1f}, "
                f"{classify_performance(new_score)}, Utility U={new_util}/100)."
            )
            state["history"].append({"q": q, "a": reply})
            return reply

        # 2. Goal-seeking optimization query
        goal_match = re.search(r"(?:reach|get|score|target|aim)[^\d]{0,14}(\d+(?:\.\d+)?)", lower)
        if goal_match:
            val = float(goal_match.group(1))
            target = val * 10.0 if ("cgpa" in lower or val <= 10.0) else val
            plan = self.plan_for_target(f, target)
            if not plan["steps"]:
                reply = plan["summary"]
            else:
                step_txt = " ".join(f"{s['step']}) [{s['action_id']}] {s['action']}" for s in plan["steps"][:4])
                reply = f"{plan['summary']} Agent Action Plan: {step_txt}"
            state["history"].append({"q": q, "a": reply})
            return reply

        # 3. Feature importance / utility / agent reasoning
        if any(k in lower for k in ("most", "driver", "factor", "affect", "important", "why", "model", "utility", "agent")):
            top = interventions[0]
            imp = sorted(self.metrics["feature_importances"].items(), key=lambda kv: kv[1], reverse=True)[:3]
            imp_str = ", ".join(f"{FEATURE_LABELS[k]} ({v}%)" for k, v in imp)
            reply = (
                f"Agent Utility U(s)={res['utility_score']}/100 (Predicted {score:.1f}/100, {res['category']}). "
                f"Top global model drivers: {imp_str}. "
                f"Selected autonomous action [{top['action_id']}]: {top['recommendation']}"
            )
        elif any(k in lower for k in ("risk", "fail", "pass", "warn")):
            reply = (
                f"Academic risk is {risk} (predicted {score:.1f}/100). Key risk factors detected: {', '.join(res['risk_reasons'])}. "
                f"Highest-ROI action [{interventions[0]['action_id']}]: {interventions[0]['recommendation']}"
            )
        elif any(k in lower for k in ("cgpa", "gpa", "grade")):
            reply = (
                f"Expected CGPA is {res['expected_cgpa']:.1f}/10 compared to previous CGPA {res['previous_cgpa']:.2f}/10 "
                f"({res['cgpa_delta']:+.1f}). Executing [{interventions[0]['action_id']}] can raise it toward {interventions[0]['new_predicted_score']/10:.1f}/10."
            )
        elif any(k in lower for k in ("attend", "class")):
            reply = (
                f"Your attendance is {f['attendance']:.1f}% and participation is {f['participation']:.1f}%. "
                + ("Raising attendance toward 88% is critical for exam eligibility and score stability." if f["attendance"] < 75 else "Your attendance meets eligibility; keep engaging actively in lectures.")
            )
        elif any(k in lower for k in ("habit", "study", "hour", "time")):
            reply = (
                f"You study {f['study_hours']:.1f} hrs/day using {res['habit_label']}. "
                "Combining consistent daily hours (3.5–5 hrs) with Active Recall yields the strongest utility gain."
            )
        else:
            reply = (
                f"Agent Cycle #{res['agent_trace']['cycle_id']} ({res['category']} · {score:.1f}/100 · U={res['utility_score']}): "
                f"Top action [{interventions[0]['action_id']}] -> {interventions[0]['recommendation']} "
                "Ask me: 'How do I reach 85?' or 'What if attendance is 92 and study hours 5?'"
            )

        state["history"].append({"q": q, "a": reply})
        return reply
