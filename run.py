"""Direct Python runner for Backend and Frontend that bypasses blocked .exe launcher binaries."""
import sys
import os

def run_backend():
    print("Starting VERITRACE AI Backend (FastAPI via Python module)...")
    backend_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backend")
    sys.path.insert(0, backend_dir)
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)

def run_frontend():
    print("Starting VERITRACE AI Frontend (Streamlit via Python module)...")
    frontend_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend")
    from streamlit.web import cli as stcli
    sys.argv = ["streamlit", "run", os.path.join(frontend_dir, "streamlit_app.py")]
    sys.exit(stcli.main())

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "backend":
        run_backend()
    elif len(sys.argv) > 1 and sys.argv[1] == "frontend":
        run_frontend()
    else:
        print("Usage:")
        print("  python run.py backend   # Launches FastAPI backend")
        print("  python run.py frontend  # Launches Streamlit dashboard")
