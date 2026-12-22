"""Load LPVIS outputs into PostGIS (run after scripts 11 and 31).

    docker compose up -d db
    python api/load_postgis.py            # uses DATABASE_URL or the docker-compose default
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import geopandas as gpd
import pandas as pd
from sqlalchemy import create_engine, text

from lpvis.config import load_config

cfg = load_config()
P = cfg["paths"]["processed"]
url = os.getenv("DATABASE_URL", "postgresql://lpvis:lpvis@localhost:5432/lpvis")
eng = create_engine(url)

with eng.begin() as c:
    c.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))

# step 31 final layer: wealth quintiles over inhabited cells, priority cells with bootstrap probability
layer = sorted(n for n in gpd.list_layers(P / "lpvis_final.gpkg").name if n.startswith("lpvis_final_"))[-1]
cells = gpd.read_file(P / "lpvis_final.gpkg", layer=layer).to_crs(4326)
cells.to_postgis("cells", eng, if_exists="replace", index=False)

# per-year values; the all-cell quintile columns are dropped (they rank empty cropland as poorest)
pd.read_csv(P / "wealth_500m.csv").drop(columns=["wealth_quintile", "wealth_pct"], errors="ignore").to_sql(
    "cell_years", eng, if_exists="replace", index=False)
mouza = gpd.read_file(P / "base.gpkg", layer="mouza").to_crs(4326)
mouza.to_postgis("mouzas", eng, if_exists="replace", index=False)
pd.read_csv(P / "wealth_mouza.csv").to_sql("mouza_years", eng, if_exists="replace", index=False)
pd.read_csv(P / "wealth_tehsil.csv").to_sql("tehsil_years", eng, if_exists="replace", index=False)

with eng.begin() as c:
    c.execute(text("CREATE INDEX IF NOT EXISTS cells_gix ON cells USING GIST (geometry)"))
    c.execute(text("CREATE UNIQUE INDEX IF NOT EXISTS cells_id ON cells (cell_id)"))
    c.execute(text("CREATE INDEX IF NOT EXISTS cell_years_id ON cell_years (cell_id, year)"))
    c.execute(text("CREATE INDEX IF NOT EXISTS mouzas_gix ON mouzas USING GIST (geometry)"))
    c.execute(text('CREATE INDEX IF NOT EXISTS mouza_years_id ON mouza_years ("PULSEID", year)'))
    c.execute(text("ANALYZE"))
print(f"loaded {len(cells):,} cells and {len(mouza)} mouzas into {url.split('@')[-1]}")
