# PredictLab AI - Complete Hackathon Prototype

## IMPORTANT ML FLOW
1. dataset.csv = training data
2. train_model.py = trains Random Forest
3. model.pkl = saved trained model
4. app.py = Flask server
5. Simulate 50 PCs = creates demonstration PC readings
6. Trained model predicts each PC's failure risk

## Run on Windows
Open this folder in VS Code.

### Step 1
python -m venv venv

### Step 2
venv\Scripts\activate

### Step 3
pip install -r requirements.txt

### Step 4 - TRAIN THE ML MODEL
python train_model.py

You should see Accuracy, Precision, Recall and F1 score.
This creates model.pkl and metrics.json.

### Step 5 - START THE WEBSITE
python app.py

Open:
http://127.0.0.1:5000

Click "Simulate 50 PCs".

## Real deployment
agent.py is the monitoring-agent prototype. Each real lab computer can run
a configured agent and send health readings to one central server over LAN.

## Important limitation
The included dataset is SYNTHETIC and is only for demonstrating the ML pipeline.
It is not real historical failure data from a college laboratory.
For real deployment, train using actual maintenance/failure history.


## NEW: Student / Professor PC Usage Tracking
When the website opens, users choose Student or Professor. Students log in with name, unique ID and PC number. Their login time is stored in SQLite (`predictlab.db`). Students must use the Logout button before shutting down. Professors keep the original PredictLab AI dashboard and now also get a Student & PC Usage panel showing active users, login/logout times and session duration.

The SQLite database is created automatically when `app.py` starts.

## GitHub upload (Windows PowerShell)
If Git reports `remote origin already exists`, update the URL instead of adding another remote:
```powershell
git remote -v
git remote set-url origin https://github.com/hexahack26-sih/labsync_ai.git
git push -u origin main
```
Make sure the repository `hexahack26-sih/labsync_ai` exists on GitHub and your account has access. If it does not exist, create it as an empty repository first. A `Repository not found` error is a GitHub URL/access issue, not a project-code issue.
