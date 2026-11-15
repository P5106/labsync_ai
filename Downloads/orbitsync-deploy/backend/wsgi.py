"""Production entry point:  gunicorn --chdir backend -w 1 --threads 8 wsgi:app

Keep ONE worker process: the live FIRMS refresh runs as a background thread inside the app, and several workers
would each download the same data. Threads give plenty of concurrency for this read-mostly API.
"""
from app import create_app

app = create_app()
