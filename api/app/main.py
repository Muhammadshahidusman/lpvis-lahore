"""LPVIS read-only API.

Endpoints
  GET /health                             backend, latest year
  GET /model                              map model, CV score, validation legs, priority-cell count
  GET /cells/{cell_id}?year=2024          estimate, 80% interval, quintile (inhabited cells only), heat class,
                                          priority flag and bootstrap probability for one cell
  GET /locate?lon=74.34&lat=31.52         the cell containing a point (same fields as /cells)
  GET /mouzas/{pulseid}?year=2024         building-weighted mouza summary
  GET /tehsils?year=2024                  all tehsil summaries, poorest first
  GET /priority?limit=50                  poorest-and-hottest inhabited cells, most certain (p_priority) first
  GET /docs                               interactive documentation (Swagger)
  GET /                                   the web map (web/lpvis_map.html)

Data come from Dataset/Processed by default (no database needed). Set DATABASE_URL to use PostGIS
after running api/load_postgis.py.
Area-level planning estimates only: never use them to judge individual households.
"""
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse

from .store import ROOT, open_store

store = open_store()
app = FastAPI(title="LPVIS API", version="0.3.0",
              description="Lahore Poverty & Vulnerability Intelligence Service. Relative wealth estimates at "
                          "500 m for area-level planning. Not for household eligibility decisions.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])


def _year(year: int | None) -> int:
    return year or store.latest_year()


@app.get("/health")
def health():
    return {"status": "ok", "backend": store.name, "latest_year": store.latest_year()}


@app.get("/model")
def model():
    return store.model_info()


@app.get("/cells/{cell_id}")
def cell(cell_id: str, year: int | None = Query(None, ge=2017, le=2030)):
    y = _year(year)
    rec = store.cell(cell_id, y)
    if rec is None:
        raise HTTPException(404, f"no estimate for {cell_id} in {y}")
    return rec


@app.get("/locate")
def locate(lon: float = Query(..., ge=73.9, le=74.8), lat: float = Query(..., ge=31.1, le=31.8),
           year: int | None = Query(None, ge=2017, le=2030)):
    cid = store.locate(lon, lat)
    if cid is None:
        raise HTTPException(404, "point is outside the LPVIS grid")
    return cell(cid, year)


@app.get("/mouzas/{pulseid}")
def mouza(pulseid: int, year: int | None = Query(None, ge=2017, le=2030)):
    y = _year(year)
    rec = store.mouza_summary(pulseid, y)
    if rec is None:
        raise HTTPException(404, f"no mouza {pulseid} in {y}")
    return rec


@app.get("/tehsils")
def tehsils(year: int | None = Query(None, ge=2017, le=2030)):
    return store.tehsils(_year(year))


@app.get("/priority")
def priority(limit: int = Query(50, ge=1, le=1000)):
    return store.priority(limit)


MAP = ROOT / "web" / "lpvis_map.html"


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(MAP) if MAP.exists() else RedirectResponse("/docs")
