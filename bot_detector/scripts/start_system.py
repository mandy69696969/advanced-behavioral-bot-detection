import subprocess
import time
import os
import signal
import sys

def run():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print(f"Starting Bot Detector SaaS Platform...")
    
    # 1. Start API
    api_proc = subprocess.Popen(
        ["uvicorn", "bot_detector.api.main:app", "--host", "0.0.0.0", "--port", "8000"],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    print("  [✓] Starting API Server on http://localhost:8000")
    
    # 2. Start Demo Server
    demo_proc = subprocess.Popen(
        [sys.executable, "demo/backend/demo_server.py"],
        cwd=os.path.join(root, "bot_detector"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    print("  [✓] Starting Demo Dashboard on http://localhost:8080")
    
    time.sleep(3) # Give them time to bind
    
    print("\nSystem is READY.")
    print("Press Ctrl+C to stop all servers.")
    
    try:
        while True:
            # Check if processes are still alive
            if api_proc.poll() is not None:
                print("API Server stopped unexpectedly.")
                break
            if demo_proc.poll() is not None:
                print("Demo Server stopped unexpectedly.")
                break
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping servers...")
        api_proc.terminate()
        demo_proc.terminate()

if __name__ == "__main__":
    run()
