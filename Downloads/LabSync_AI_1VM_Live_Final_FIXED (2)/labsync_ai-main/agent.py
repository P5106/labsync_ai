import psutil
import requests
import socket
import time

SERVER_URL = "http://192.168.1.100:5000/api/predict"


def collect_data():

    cpu = psutil.cpu_percent(interval=1)

    ram = psutil.virtual_memory().percent

    disk = psutil.disk_usage("C:\\").percent

    uptime_seconds = time.time() - psutil.boot_time()
    uptime_hours = uptime_seconds / 3600

    return {
        "pc_id": socket.gethostname(),
        "cpu_usage": cpu,
        "ram_usage": ram,
        "disk_usage": disk,
        "uptime_hours": round(uptime_hours, 2)
    }


while True:

    data = collect_data()

    try:
        response = requests.post(
            SERVER_URL,
            json=data,
            timeout=5
        )

        print("Sent:", data)
        print("Server:", response.json())

    except Exception as e:
        print("Could not contact server:", e)

    time.sleep(30)