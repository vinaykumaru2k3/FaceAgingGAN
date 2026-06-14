# FaceAgingGAN Architecture

## Overview
FaceAgingGAN is evolving from a set of isolated PyTorch scripts into a full-stack application. 

### Backend
- **Framework:** FastAPI
- **Models:** 
  - `HRFAE` (High Resolution Face Age Editing)
  - `pSp` (Pixel2Style2Pixel)
- **Environment:** Python 3.10+, PyTorch 2.x

### Frontend
- **Framework:** Vanilla HTML/JS + Rich Vanilla CSS
- **Features:** Unified dashboard for sketch-to-face and age progression.

## Project Structure (Target)
```text
/api                 # FastAPI application
  /routers           # API endpoints
  /services          # Model inference wrappers
/docs                # Project documentation
/frontend            # Web UI
/HRFAE               # Age progression model code
/sketch-to-face      # pSp model code
```
