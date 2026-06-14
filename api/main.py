from dotenv import load_dotenv
load_dotenv()  # loads .env from the project root automatically

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
import uvicorn
import shutil
import os
import uuid
from pathlib import Path
from fastapi.staticfiles import StaticFiles

from services.hrfae_service import hrfae_service
from services.psp_service import sketch_service

app = FastAPI(title="FaceAgingGAN Unified API", description="API for Age Progression and Sketch-to-Face")

TEMP_DIR = Path("temp_uploads")
TEMP_DIR.mkdir(exist_ok=True)
OUT_DIR = Path("temp_outputs")
OUT_DIR.mkdir(exist_ok=True)

ROOT_DIR = Path(__file__).parent.parent
frontend_dir = ROOT_DIR / "frontend"

@app.post("/api/age-progression")
async def age_progression(image: UploadFile = File(...), source_age: int = Form(25), target_age: int = Form(65)):
    file_id = str(uuid.uuid4())
    temp_path = TEMP_DIR / f"{file_id}_{image.filename}"
    out_path = OUT_DIR / f"{file_id}_aged.jpg"
    
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(image.file, buffer)
    
    try:
        hrfae_service.process(str(temp_path), str(out_path), source_age=source_age, target_age=target_age)
        return FileResponse(out_path)
    finally:
        if temp_path.exists():
            os.remove(temp_path)

@app.post("/api/sketch-to-face")
async def sketch_to_face(image: UploadFile = File(...)):
    file_id = str(uuid.uuid4())
    temp_path = TEMP_DIR / f"{file_id}_{image.filename}"
    out_path = OUT_DIR / f"{file_id}_realistic.jpg"
    
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(image.file, buffer)
    
    try:
        sketch_service.process(str(temp_path), str(out_path))
        return FileResponse(out_path)
    finally:
        if temp_path.exists():
            os.remove(temp_path)

# Mount the static frontend directory (must be at the end to not catch API routes)
app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
