from flask import Flask,render_template,jsonify,request
from model_utils import predict
import random
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

app=Flask(__name__)
pcs={}
DB_PATH=Path(__file__).with_name("predictlab.db")

def db_connect():
    conn=sqlite3.connect(DB_PATH)
    conn.row_factory=sqlite3.Row
    return conn

def init_db():
    conn=db_connect()
    conn.execute("""CREATE TABLE IF NOT EXISTS student_sessions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_token TEXT UNIQUE NOT NULL,
        student_name TEXT NOT NULL,
        student_id TEXT NOT NULL,
        pc_id TEXT NOT NULL,
        login_time TEXT NOT NULL,
        logout_time TEXT,
        status TEXT NOT NULL DEFAULT 'Active'
    )""")
    conn.commit()
    conn.close()

init_db()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/pcs")
def get_pcs():
    return jsonify(list(pcs.values()))

@app.route("/api/student/login", methods=["POST"])
def student_login():
    data=request.get_json(silent=True) or {}
    name=data.get("student_name","").strip()
    student_id=data.get("student_id","").strip()
    pc_id=data.get("pc_id","").strip().upper()
    if not name or not student_id or not pc_id:
        return jsonify({"error":"Student name, unique ID and PC number are required."}),400

    conn=db_connect()
    active=conn.execute("SELECT id FROM student_sessions WHERE pc_id=? AND status='Active'",(pc_id,)).fetchone()
    if active:
        conn.close()
        return jsonify({"error":f"{pc_id} is already being used by another active student. Please use the correct PC number or ask the student to logout."}),409

    token=str(uuid.uuid4())
    login_time=datetime.now().astimezone().isoformat(timespec="seconds")
    conn.execute("INSERT INTO student_sessions(session_token,student_name,student_id,pc_id,login_time,status) VALUES(?,?,?,?,?,?)",
                 (token,name,student_id,pc_id,login_time,"Active"))
    conn.commit()
    conn.close()
    return jsonify({"session_token":token,"student_name":name,"student_id":student_id,"pc_id":pc_id,"login_time":login_time,"status":"Active"})

@app.route("/api/student/logout", methods=["POST"])
def student_logout():
    data=request.get_json(silent=True) or {}
    token=data.get("session_token","")
    if not token:
        return jsonify({"error":"Session token is required."}),400
    conn=db_connect()
    row=conn.execute("SELECT * FROM student_sessions WHERE session_token=? AND status='Active'",(token,)).fetchone()
    if not row:
        conn.close()
        return jsonify({"error":"No active student session found."}),404
    logout_time=datetime.now().astimezone().isoformat(timespec="seconds")
    conn.execute("UPDATE student_sessions SET logout_time=?, status='Logged Out' WHERE session_token=?",(logout_time,token))
    conn.commit()
    conn.close()
    return jsonify({"message":"Logout successful.","logout_time":logout_time})

@app.route("/api/student/current/<token>")
def current_student(token):
    conn=db_connect()
    row=conn.execute("SELECT * FROM student_sessions WHERE session_token=?",(token,)).fetchone()
    conn.close()
    if not row:
        return jsonify({"error":"Session not found."}),404
    return jsonify(dict(row))

@app.route("/api/student/sessions")
def student_sessions():
    conn=db_connect()
    rows=conn.execute("SELECT id,student_name,student_id,pc_id,login_time,logout_time,status FROM student_sessions ORDER BY id DESC").fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])

@app.route("/api/simulate",methods=["POST"])
def simulate():
    # Demo distribution: 3 Critical, 12 At Risk, 35 Healthy.
    # This makes all three categories clearly visible during the hackathon demo.
    critical_data = [
        dict(temperature=90,cpu_usage=92,ram_usage=91,disk_usage=96,disk_health=60,
             system_errors=38,crash_count=7,uptime_hours=450,age_years=6),
        dict(temperature=87,cpu_usage=90,ram_usage=93,disk_usage=95,disk_health=64,
             system_errors=31,crash_count=6,uptime_hours=420,age_years=6),
        dict(temperature=84,cpu_usage=89,ram_usage=90,disk_usage=93,disk_health=67,
             system_errors=27,crash_count=5,uptime_hours=400,age_years=6)
    ]

    at_risk_data = [
        dict(temperature=66,cpu_usage=79,ram_usage=59,disk_usage=53,disk_health=81,system_errors=18,crash_count=1,uptime_hours=396,age_years=2),
        dict(temperature=73,cpu_usage=83,ram_usage=66,disk_usage=57,disk_health=79,system_errors=4,crash_count=2,uptime_hours=367,age_years=6),
        dict(temperature=60,cpu_usage=66,ram_usage=82,disk_usage=66,disk_health=76,system_errors=14,crash_count=4,uptime_hours=240,age_years=4),
        dict(temperature=80,cpu_usage=81,ram_usage=56,disk_usage=49,disk_health=88,system_errors=5,crash_count=3,uptime_hours=218,age_years=5),
        dict(temperature=56,cpu_usage=76,ram_usage=81,disk_usage=84,disk_health=88,system_errors=15,crash_count=2,uptime_hours=194,age_years=5),
        dict(temperature=55,cpu_usage=82,ram_usage=71,disk_usage=74,disk_health=76,system_errors=18,crash_count=0,uptime_hours=219,age_years=6),
        dict(temperature=78,cpu_usage=79,ram_usage=64,disk_usage=59,disk_health=86,system_errors=11,crash_count=3,uptime_hours=214,age_years=5),
        dict(temperature=58,cpu_usage=77,ram_usage=81,disk_usage=50,disk_health=76,system_errors=14,crash_count=0,uptime_hours=281,age_years=6),
        dict(temperature=77,cpu_usage=77,ram_usage=68,disk_usage=63,disk_health=90,system_errors=20,crash_count=3,uptime_hours=300,age_years=3),
        dict(temperature=56,cpu_usage=63,ram_usage=63,disk_usage=45,disk_health=73,system_errors=9,crash_count=4,uptime_hours=101,age_years=5),
        dict(temperature=70,cpu_usage=72,ram_usage=75,disk_usage=70,disk_health=82,system_errors=11,crash_count=2,uptime_hours=260,age_years=4),
        dict(temperature=68,cpu_usage=80,ram_usage=70,disk_usage=61,disk_health=83,system_errors=13,crash_count=2,uptime_hours=275,age_years=4)
    ]

    for i in range(1, 51):
        if i <= 3:
            d = critical_data[i-1]
        elif i <= 15:
            d = at_risk_data[i-4]
        else:
            d = dict(
                temperature=random.randint(42,64),
                cpu_usage=random.randint(15,60),
                ram_usage=random.randint(25,68),
                disk_usage=random.randint(25,82),
                disk_health=random.randint(88,100),
                system_errors=random.randint(0,7),
                crash_count=random.randint(0,2),
                uptime_hours=random.randint(10,240),
                age_years=random.randint(1,5)
            )

        pc_id=f"PC-{i:02d}"
        pcs[pc_id]={"pc_id":pc_id,**d,**predict(d)}

    return jsonify(list(pcs.values()))

@app.route("/api/predict",methods=["POST"])
def api_predict():
    d=request.get_json()
    pc_id=d.get("pc_id","UNKNOWN")
    pcs[pc_id]={"pc_id":pc_id,**d,**predict(d)}
    return jsonify(pcs[pc_id])

if __name__=="__main__":
    app.run(host="0.0.0.0",port=5000,debug=True)
