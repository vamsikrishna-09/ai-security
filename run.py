"""
Master Entrypoint CLI Runner for AI SOC Assistant.
Supports commands: train, api, dashboard, evaluate, test
"""

import sys
import os
import argparse
import subprocess

def main():
    parser = argparse.ArgumentParser(description="AI-Powered SOC Security Operations Assistant CLI")
    parser.add_argument("mode", choices=["train", "api", "dashboard", "test", "evaluate"], help="Execution mode")
    parser.add_argument("--port", type=int, default=8000, help="Port for API or Streamlit")
    
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, project_root)

    if args.mode == "train" or args.mode == "evaluate":
        print("=== Initiating Model Training & Evaluation Pipeline ===")
        from src.models.train import train_and_evaluate_all
        train_and_evaluate_all()

    elif args.mode == "api":
        print(f"=== Launching FastAPI Production REST Service on port {args.port} ===")
        import uvicorn
        uvicorn.run("api.app:app", host="0.0.0.0", port=args.port, reload=True)

    elif args.mode == "dashboard":
        print(f"=== Launching Streamlit SOC Analyst Dashboard on port {args.port} ===")
        cmd = [sys.executable, "-m", "streamlit", "run", os.path.join(project_root, "dashboard", "app.py"), "--server.port", str(args.port)]
        subprocess.run(cmd)

    elif args.mode == "test":
        print("=== Running Pytest Suite ===")
        cmd = [sys.executable, "-m", "pytest", os.path.join(project_root, "tests"), "-v"]
        subprocess.run(cmd)

if __name__ == "__main__":
    main()
