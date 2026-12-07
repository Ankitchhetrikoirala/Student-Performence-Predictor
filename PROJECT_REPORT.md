# Project Report — BTAM531 Artificial Intelligence

## Title
Intelligent Student Performance Prediction & Autonomous Academic Improvement AI Agent

## Why This Is an Intelligent Agent (Not Just a Static Predictor)
Following Russell & Norvig's Intelligent Agent architecture, `IntelligentAcademicAgent` (`agent.py`) operates as a **Utility-Based, Goal-Based Learning Agent** with persistent SQLite episodic belief memory (`academic_agent.db`):

1. **Sensors (`perceive`):** Ingests and validates 8 student academic & behavioral indicators (`previous_marks`, `previous_cgpa`, `attendance`, `study_hours`, `assignment_completion`, `internal_marks`, `participation`, `learning_habit_score`) plus target goals and natural-language queries.
2. **World Model (`train_model.py`):** A Hybrid ML Ensemble (standardized L2-Regularized Ridge Linear Regression + Distance-Weighted k-NN, `k=13`) trained on 320 synthetic records and evaluated on 80 held-out records (`Test MAE: 3.1 marks`, `RMSE: 3.74`, `R²: 0.931`).
3. **Utility Function (`evaluate_utility`):** Computes multi-objective utility `U(s)` balancing predicted final marks, the 75% attendance eligibility penalty, and sustainable study-habit efficiency.
4. **Deliberation & Goal-Based Search (`simulate_interventions`, `plan_for_target`):** Runs counterfactual simulations over the Agent's discrete Action Space (`RaiseAttendance`, `OptimizeStudyBlock`, `ClearPendingAssignments`, `TargetedInternalPrep`, `BoostClassEngagement`, `AdoptActiveRecall`) and performs greedy best-first search to achieve any target score or CGPA.
5. **Actuators (`generate_autonomous_actuators`):** Autonomously synthesizes a weekly study schedule, triggers attendance/risk escalation alerts, and records every cycle in SQLite (`academic_agent.db`).
6. **Learning & Adaptation:** Compares each new cycle against the student's stored prior belief state in SQLite to track score progression (`+Δ` / `-Δ`) and adapt the top selected action.

## PEAS Specification
- **Performance Measure:** Held-out MAE/RMSE/R², utility score `U(s)`, attendance eligibility (`>=75%`), and target goal completion.
- **Environment:** Student academic records, IA-1/IA-2 & semester marks, attendance logs, and study routines.
- **Actuators:** Autonomous weekly study schedule, escalation alerts, counterfactual goal roadmap, and SQLite memory log.
- **Sensors:** 8-feature student profile inputs, target score goal, and natural-language queries.

## Limitations & Ethics
Training records (`students.csv`) are synthetic; predictions are educational decision-support estimates rather than official institutional grades.
