<<<<<<< HEAD
# Intelligent Academic AI Agent (BTAM531)

An autonomous **Utility-Based & Goal-Based Intelligent AI Agent** built in Python + Flask + SQLite (`academic_agent.db`) that perceives student academic/study indicators, predicts outcomes via a Hybrid ML World Model, computes utility `U(s)`, searches counterfactual interventions, executes autonomous study-plan & alert actuators, and learns across interactions.

## Project Structure
- `app.py` — Flask server hosting `Student.html` and Intelligent Agent APIs (`/api/predict`, `/api/goal`, `/api/agent/chat`, `/api/agent/history`, `/api/model/info`, `/api/project-files`).
- `train_model.py` — Generates `students.csv` (400 8-feature records) and trains `HybridMLPredictor` (L2-Regularized Ridge Regression + Distance-Weighted k-NN, `k=13`), logging Test MAE, RMSE, R², and feature importances.
- `agent.py` — Implements `IntelligentAcademicAgent` and `AgentMemoryDB` (SQLite belief memory `academic_agent.db`) with PEAS specification, `U(s)` utility scoring, counterfactual action simulation, goal-seeking best-first search, and autonomous schedule/alert actuators.
- `Student.html` — Responsive web interface with Student/Faculty portals, live Intelligent Agent PEAS & Execution Trace panel, Goal Optimizer, and AI Agent chat.

## How to Run
```bash
pip install -r requirements.txt
python train_model.py
python app.py
```
Then open `http://127.0.0.1:8000` in your browser.
=======
# Student-Performence-Predictor
>>>>>>> 98c8ce6f28dedb9cf45d6d1306c163746834d69b
