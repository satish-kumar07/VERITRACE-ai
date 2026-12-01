"""Direct Python runner for Backend that bypasses blocked .exe launcher binaries."""
import sys
import os


def run_backend():
    print("Starting VERITRACE AI Backend (FastAPI via Python module)...")
    backend_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backend")
    sys.path.insert(0, backend_dir)
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)


if __name__ == "__main__":
    if len(sys.argv) <= 1 or sys.argv[1] == "backend":
        run_backend()
    else:
        print("Usage:")
        print("  python run.py           # Launches FastAPI backend")
        print("  python run.py backend   # Launches FastAPI backend")
