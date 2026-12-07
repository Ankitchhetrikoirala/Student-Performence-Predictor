# Project Report — BTAM531 Artificial Intelligence

## Title
**TDT University Performance Predictor — Intelligent Student Performance Prediction & Autonomous Academic Improvement AI Agent**

---

## 1. Problem Statement
Students and faculty often lack an integrated, proactive system that combines academic record management with intelligent, forward-looking performance forecasting. Traditional portals only display past marks without explaining which study habits or attendance gaps drive future outcomes, or how to reach a target grade.

## 2. Objective
Design and develop a **Working Intelligent AI Agent** in Python (`app.py`, `train_model.py`, `agent.py`) paired with an interactive web portal (`Student.html`) that:
- Perceives 8 academic and personal study indicators.
- Predicts expected final marks and CGPA using a trained Machine Learning ensemble.
- Evaluates multi-objective utility `U(s)` and academic risk (`Low`, `Moderate`, `High`).
- Runs counterfactual "what-if" simulations and goal-based search to recommend the highest-impact study actions.
- Autonomously generates a weekly study schedule, triggers escalation alerts, and learns across cycles using persistent SQLite memory (`academic_agent.db`).

---

## 3. Intelligent Agent Architecture (PEAS)
Following Russell & Norvig's Intelligent Agent framework, `IntelligentAcademicAgent` (`agent.py`) operates as a **Utility-Based, Goal-Based Learning Agent**:

- **Performance Measure:** Held-out test accuracy (`MAE`, `RMSE`, `R²`), utility score `U(s)`, attendance eligibility (`>= 75%`), and target-goal achievement.
- **Environment:** Student academic records, IA-1 / IA-2 & semester examination marks, attendance logs, and study routines (`BTAM531`–`BTCS544`).
- **Actuators:**
  - Autonomous Weekly Study Schedule generator
  - Escalation Alerts (`ATTENDANCE_ESCALATION`, `HIGH_RISK_INTERVENTION`)
  - Counterfactual Goal-Path Optimizer (`plan_for_target`)
  - Persistent SQLite Belief Memory logger (`AgentMemoryDB` → `academic_agent.db`)
- **Sensors:** 8-feature student profile inputs, target score goals, and natural-language user queries.

---

## 4. Machine Learning World Model (`train_model.py`)
- **Dataset (`students.csv`):** 400 synthetic student records across 8 features:
  1. `previous_marks` (0–100)
  2. `previous_cgpa` (0–10)
  3. `attendance` (0–100%)
  4. `study_hours` (0–12 hrs/day)
  5. `assignment_completion` (0–100%)
  6. `internal_marks` (0–100)
  7. `participation` (0–100%)
  8. `learning_habit_score` (0–100)
- **Model:** `HybridMLPredictor` combining standardized **L2-Regularized Ridge Linear Regression** (`alpha = 2.0`) and **Distance-Weighted k-Nearest Neighbors** (`k = 13`), evaluated on an 80/20 train/test split (`320` train / `80` test):
  - **Test MAE:** `3.1` marks
  - **Test RMSE:** `3.74` marks
  - **Test R²:** `0.931`
- **Top Standardized Feature Importances:**
  - Study Hours / Day (`23.1%`), Internal Exam Marks (`18.7%`), Previous Semester Marks (`15.1%`), Previous CGPA (`14.3%`), Assignment Completion % (`9.0%`), Attendance % (`8.8%`), Learning Habit Score (`7.3%`), Class Participation % (`3.7%`).

---

## 5. Web Portal & Role-Based Features (`Student.html` + `app.py`)
- **Authentication:** Separate **Student Login**, **Faculty Login** (10 faculty members mapped to `BTAM531`–`BTCS544`), and **Student Sign Up**.
- **Faculty Portal:** Subject-scoped IA-1 (`/25`), IA-2 (`/25`), and Semester Exam (`/100`) marks upload (inline, bulk CSV), plus 5-dimension **Academic Records** filtering (Semester, Year, Specialization, Subject, Individual Student).
- **Student Portal:** **AI Performance Predictor** (with 6-bar comparison chart, 5-meter study analysis, Goal Optimizer, Agent Trace, and AI Chat) plus 13 academic modules (Fee Details, Receipts, Course Enrollment, Class & Exam Timetable, Attendance, Lesson Plan, IA/Sem Scores, Mentoring, Exam Registration, Result Grade Card, Feedback, Student Data Update, and Revaluation).

---

## 6. Limitations & Ethics
- Training data (`students.csv`) is synthetically generated; predictions are educational decision-support estimates rather than official university grades.
- Risk rules and forecasts should support—never replace—faculty advising.

## 7. How to Run
```powershell
pip install -r requirements.txt
python train_model.py
python app.py
```
Open `http://127.0.0.1:8000` in your browser.

## 8. Viva Talking Points
- **Why is this an Intelligent Agent and not just an ML model?** It implements the full PEAS loop: perceives 8 sensors, evaluates multi-objective utility `U(s)`, runs counterfactual world-model search, executes autonomous actuators (weekly schedule + alerts), and tracks belief state in SQLite (`academic_agent.db`) to adapt across cycles.
- **Why a Hybrid Ensemble?** Ridge Regression captures global linear trends and interpretable feature weights, while Distance-Weighted k-NN captures local nonlinear neighborhoods (`Test R² = 0.931`, `MAE = 3.1`).
- **Biggest Limitation?** Synthetic training data cannot validate real-world institutional grading accuracy without consented historical transcripts.
