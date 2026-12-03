import json
import subprocess
import sys
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
INPUT_FILE = OUT_DIR / "current_patient_input.json"
RESULT_FILE = OUT_DIR / "test_central_result.json"

app = FastAPI(title="Central Result Fetcher")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


class PatientInput(BaseModel):
    age_years: float
    gender: int
    height: float
    weight: float
    ap_hi: float
    ap_lo: float
    cholesterol: int
    gluc: int
    smoke: int
    alco: int
    active: int


def fetch_test_py_result() -> dict:
    if not RESULT_FILE.exists():
        raise FileNotFoundError("test_central_result.json not found. Run test.py first.")
    payload = json.loads(RESULT_FILE.read_text(encoding="utf-8"))
    return payload.get("result", payload)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.get("/fetch-test-result")
async def get_test_result():
    try:
        return fetch_test_py_result()
    except FileNotFoundError as exc:
        return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.post("/run-and-fetch")
async def run_and_fetch(patient: PatientInput):
    INPUT_FILE.write_text(json.dumps(patient.model_dump(), indent=2), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(BASE_DIR / "test.py")],
        cwd=str(BASE_DIR),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return JSONResponse(
            status_code=500,
            content={"detail": "test.py failed", "stderr": proc.stderr},
        )
    return fetch_test_py_result()