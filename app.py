# app.py
from flask import Flask, render_template, request, jsonify, Response
import queue
import threading
import sys
import io
from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file
# Import your pipeline logic from the script you provided
from pipeline import run_pipeline, OUT

app = Flask(__name__)

# A queue to hold log messages for the SSE stream
log_queue = queue.Queue()

class StreamToQueue(io.StringIO):
    """Custom stream to capture stdout and push it to a queue."""
    def write(self, text):
        if text.strip():
            log_queue.put(text)
        sys.__stdout__.write(text) # Also print to actual console

def run_pipeline_thread(user_prompt):
    """Runs the pipeline in a background thread."""
    # Redirect stdout to capture logs
    old_stdout = sys.stdout
    sys.stdout = StreamToQueue()
    
    try:
        log_queue.put("[SYSTEM] Pipeline Started...\n")
        run_pipeline(user_prompt)
        log_queue.put("[SYSTEM] Pipeline Finished.\n")
    except Exception as e:
        log_queue.put(f"[ERROR] Pipeline failed: {str(e)}\n")
    finally:
        sys.stdout = old_stdout
        log_queue.put("DONE")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/start', methods=['POST'])
def start_pipeline():
    data = request.json
    prompt = data.get('prompt')
    if not prompt:
        return jsonify({"error": "Prompt is required"}), 400

    # Clear previous logs
    while not log_queue.empty():
        log_queue.get()

    # Start pipeline in background
    thread = threading.Thread(target=run_pipeline_thread, args=(prompt,))
    thread.start()

    return jsonify({"status": "started"})

@app.route('/stream')
def stream():
    """Server-Sent Events endpoint to stream logs."""
    def generate():
        while True:
            msg = log_queue.get()
            if msg == "DONE":
                yield f"data: DONE\n\n"
                break
            # Format message for SSE
            yield f"data: {msg}\n\n"
    return Response(generate(), mimetype='text/event-stream')

# --- ADD THESE NEW ROUTES ---

@app.route('/files')
def list_files():
    """Returns a list of all generated artifacts."""
    files = []
    if OUT.exists():
        # Sort files, putting .py and .json files first
        for p in sorted(OUT.rglob("*")):
            if p.is_file() and "__pycache__" not in str(p) and not p.name.endswith(".pyc"):
                rel_path = p.relative_to(OUT).as_posix()
                files.append({"path": rel_path, "size": p.stat().st_size})
    return jsonify(files)

@app.route('/file/<path:subpath>')
def get_file(subpath):
    """Returns the text content of a specific file."""
    safe_path = (OUT / subpath).resolve()
    
    # Security: Ensure we aren't reading outside the OUT directory
    if OUT.resolve() not in safe_path.parents:
        return "Unauthorized", 403
        
    if safe_path.is_file():
        try:
            return safe_path.read_text()
        except Exception as e:
            return str(e), 500
            
    return "File not found", 404

if __name__ == '__main__':
    app.run(debug=True, port=5000)