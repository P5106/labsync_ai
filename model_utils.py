import joblib, os
import numpy as np

FEATURES=["temperature","cpu_usage","ram_usage","disk_usage","disk_health","system_errors","crash_count","uptime_hours","age_years"]

# Load the trained model ONCE when the server starts.
# This makes prediction for 50 PCs much faster.
if not os.path.exists("model.pkl"):
    raise FileNotFoundError("model.pkl missing. Run: python train_model.py")
MODEL_BUNDLE=joblib.load("model.pkl")
MODEL=MODEL_BUNDLE["model"]

def predict(data):
    model=MODEL
    X=np.array([[float(data[f]) for f in FEATURES]])
    risk=float(model.predict_proba(X)[0][1])*100

    if risk>=70: status="Critical"; priority="Critical"
    elif risk>=45: status="At Risk"; priority="High"
    elif risk>=25: status="At Risk"; priority="Medium"
    else: status="Healthy"; priority="Low"

    reasons=[]
    if float(data["temperature"])>=80: reasons.append("High temperature")
    if float(data["disk_health"])<75: reasons.append("Disk health deterioration")
    if float(data["system_errors"])>=15: reasons.append("High system errors")
    if float(data["ram_usage"])>=85: reasons.append("High RAM utilization")
    if float(data["cpu_usage"])>=85: reasons.append("High CPU utilization")
    if float(data["crash_count"])>=5: reasons.append("Frequent crashes")
    if float(data["age_years"])>=6: reasons.append("Older equipment")

    actions=[]
    if float(data["temperature"])>=80: actions.append("Inspect cooling system and clean fan/vents")
    if float(data["disk_health"])<75: actions.append("Run disk diagnostics and check SSD/HDD health")
    if float(data["system_errors"])>=15: actions.append("Review system/event logs")
    if float(data["ram_usage"])>=85: actions.append("Check RAM usage and background processes")
    if float(data["crash_count"])>=5: actions.append("Investigate repeated crashes")
    # Always provide an actionable recommendation for At Risk/Critical PCs.
    # "No immediate maintenance required" is reserved only for Healthy PCs.
    if not actions:
        if status == "Critical":
            actions = [
                "Schedule immediate technician inspection",
                "Review temperature, CPU/RAM usage and system error logs"
            ]
        elif status == "At Risk":
            actions = [
                "Schedule preventive maintenance",
                "Monitor system health and review recent error logs"
            ]
        else:
            actions = ["Continue routine monitoring"]

    if not reasons:
        if status == "Critical":
            reasons = ["Multiple health indicators are outside the normal range"]
        elif status == "At Risk":
            reasons = ["Several system-health indicators indicate elevated risk"]
        else:
            reasons = ["System health indicators are within the normal range"]

    return {"risk":round(risk,1),"status":status,"priority":priority,
            "reasons":reasons[:4],"recommendations":actions[:4]}

