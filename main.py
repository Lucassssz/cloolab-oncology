"""ClooLab Oncology — Cloud Run backend (Phase 1).

Serves the dry-lab front end and provides server-side specimen APIs so the
browser never has to call UniProt / AlphaFold directly.

Phase 1 scope (honest):
- /api/specimen/{query}  live UniProt + AlphaFold DB, resolved server-side
- /api/projects          stored project records (001 GPNMB, 002 5-ALA/ALAD)
- /api/incubate          stored verified result for GPNMB; other genes return
                         a prepared-programme status. Real CellGemma GPU
                         execution is a later phase (separate GPU service).
"""
import json
import os
import re
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

BASE = Path(__file__).parent
app = FastAPI(title="ClooLab Oncology", version="1.7.0")

KNOWN = {
    "GPNMB": "Q14956", "ALAD": "P13716", "FECH": "P22830", "EGFR": "P00533",
    "TP53": "P04637", "BRCA1": "P38398", "MYC": "P01106", "KRAS": "P01116",
}
ACCESSION_RE = re.compile(r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9][A-Z0-9]{3}[0-9]([A-Z0-9]{3}[0-9])?)$")
_cache: dict = {}
CACHE_TTL = 3600


async def resolve_accession(client: httpx.AsyncClient, query: str) -> str:
    q = query.strip().upper()
    if q in KNOWN:
        return KNOWN[q]
    if ACCESSION_RE.match(q):
        return q
    for query_str in (
        f'(gene_exact:"{query.strip()}") AND (organism_id:9606) AND (reviewed:true)',
        f"gene:{query.strip()} AND organism_id:9606 AND reviewed:true",
    ):
        r = await client.get(
            "https://rest.uniprot.org/uniprotkb/search",
            params={"query": query_str, "fields": "accession", "size": 1},
            timeout=15,
        )
        if r.status_code == 200:
            results = r.json().get("results", [])
            if results:
                return results[0]["primaryAccession"]
    raise HTTPException(status_code=404, detail=f"Could not resolve '{query}' to a human UniProt accession.")


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "cloolab-oncology", "version": "1.7.0", "time": int(time.time())}


@app.get("/api/specimen/{query}")
async def specimen(query: str):
    key = query.strip().upper()
    now = time.time()
    if key in _cache and now - _cache[key][0] < CACHE_TTL:
        return _cache[key][1]
    _proxy = os.environ.get('CLOOLAB_PROXY') or None
    _verify = os.environ.get('CLOOLAB_INSECURE') != '1'  # local-test only; never set in production
    async with httpx.AsyncClient(trust_env=False, proxy=_proxy, verify=_verify) as client:
        acc = await resolve_accession(client, query)
        r = await client.get(f"https://rest.uniprot.org/uniprotkb/{acc}", params={"format": "json"}, timeout=15)
        if r.status_code != 200:
            raise HTTPException(status_code=502, detail="UniProt lookup failed.")
        j = r.json()
        try:
            name = j["proteinDescription"]["recommendedName"]["fullName"]["value"]
        except Exception:
            name = "Unnamed protein"
        gene = None
        try:
            gene = j["genes"][0]["geneName"]["value"]
        except Exception:
            pass
        data = {
            "gene": gene or key,
            "accession": acc,
            "name": name,
            "organism": j.get("organism", {}).get("scientificName"),
            "length": (j.get("sequence") or {}).get("length"),
            "uniprot_url": f"https://www.uniprot.org/uniprotkb/{acc}/entry",
            "structure": None,
        }
        r2 = await client.get(f"https://alphafold.ebi.ac.uk/api/prediction/{acc}", timeout=15)
        if r2.status_code == 200:
            arr = r2.json()
            if arr:
                m = arr[0]
                data["structure"] = {
                    "model": m.get("modelEntityId"),
                    "plddt": round(float(m["globalMetricValue"]), 1),
                    "very_high_pct": round(m["fractionPlddtVeryHigh"] * 100),
                    "confident_pct": round(m["fractionPlddtConfident"] * 100),
                    "low_pct": round(m["fractionPlddtLow"] * 100),
                    "very_low_pct": round(m["fractionPlddtVeryLow"] * 100),
                    "alphafold_url": f"https://alphafold.ebi.ac.uk/entry/{acc}",
                }
    _cache[key] = (now, data)
    return data


@app.get("/api/projects")
async def projects():
    return json.loads((BASE / "projects.json").read_text())


class IncubateRequest(BaseModel):
    gene: str
    perturbation: str = "Small-molecule drug"
    candidate: str = ""


@app.post("/api/incubate")
async def incubate(req: IncubateRequest):
    gene = req.gene.strip().upper()
    if gene == "GPNMB":
        return {
            "status": "complete",
            "source": "stored_verified_run",
            "project": "001",
            "result": (
                "19,880 knockdowns + 15,000 compounds screened; 5 advanced to laboratory testing; "
                "NVP-BHG712 raised surface GPNMB in all 3 thyroid lines, CAR T killing enhanced in 2 of 3. "
                "Classification: LAB-VERIFIED IN PART."
            ),
        }
    return {
        "status": "prepared",
        "source": "programme_only",
        "result": (
            f"Programme '{req.candidate or req.perturbation}' prepared for {gene}. "
            "CellGemma GPU execution arrives in a later phase; no stored result on file for this gene."
        ),
    }


# ---- CellGemma results inbox (notebook -> backend -> website) ----
RESULTS: list = []


@app.post("/api/results")
async def post_result(payload: dict):
    """Receive a prediction result pushed from the Colab notebook."""
    import time as _t
    entry = {"received": int(_t.time()), "result": payload}
    RESULTS.insert(0, entry)
    del RESULTS[20:]
    return {"status": "stored", "count": len(RESULTS)}


@app.get("/api/results")
async def get_results():
    return {"results": RESULTS}


@app.get("/")
async def index():
    return FileResponse(BASE / "index.html")


@app.get("/index.html")
async def index_html():
    return FileResponse(BASE / "index.html")
