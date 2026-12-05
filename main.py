"""ClooLab Oncology — Cloud Run backend (Phase 1).

Serves the dry-lab front end and provides server-side specimen APIs so the
browser never has to call UniProt / AlphaFold directly.

Phase 1 scope (honest):
- /api/specimen/{query}  live UniProt + AlphaFold DB, resolved server-side
- /api/projects          stored project records
- /api/incubate          programme preparation for any gene; real runs via
                         a prepared-programme status. Real CellGemma GPU
                         execution is a later phase (separate GPU service).
"""
import json
import os
import re
import time
from pathlib import Path

import httpx
from fastapi import Request, FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

BASE = Path(__file__).parent
app = FastAPI(title="ClooLab Oncology", version="1.35.0")

from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://lucassssz.github.io", "http://localhost:8791", "http://127.0.0.1:8791"],
    allow_methods=["*"],
    allow_headers=["*"],
)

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
    m = re.match(r"^(.+?)\.\d+$", query.strip())
    if m:  # isoform-style names: CLDN18.2 -> CLDN18
        return await resolve_accession(client, m.group(1))
    raise HTTPException(status_code=404, detail=f"Could not resolve '{query}' to a human UniProt accession. Try the plain gene symbol (an isoform suffix like .2 is stripped automatically).")


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "cloolab-oncology", "version": "1.35.0", "time": int(time.time())}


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
        gene = gene or key
        function_text = None
        try:
            texts = []
            for c in j.get("comments", []):
                if c.get("commentType") == "FUNCTION":
                    for t in c.get("texts", []):
                        if t.get("value"):
                            texts.append(t["value"])
            if texts:
                function_text = " ".join(
                    t if t.rstrip().endswith((".", ";")) else t.rstrip() + "." for t in texts
                )[:400]
        except Exception:
            pass
        data = {
            "gene": gene,
            "accession": acc,
            "name": name,
            "organism": j.get("organism", {}).get("scientificName"),
            "length": (j.get("sequence") or {}).get("length"),
            "function": function_text,
            "uniprot_url": f"https://www.uniprot.org/uniprotkb/{acc}/entry",
            "structure": None,
            "network": None,
            "cohorts": None,
            "expression_cancer": None,
            "expression_cohorts": None,
            "normal_tissue": None,
            "dependency": None,
            "dependency_note": None,
            "pdb": None,
            "reactome": None,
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
                # Low-confidence residue ranges from the model's own PDB B-factors (pLDDT < 50)
                try:
                    rp = await client.get(m["pdbUrl"], timeout=30)
                    if rp.status_code == 200:
                        res = {}
                        for line in rp.text.splitlines():
                            if line.startswith("ATOM"):
                                try:
                                    res[int(line[22:26])] = float(line[60:66])
                                except Exception:
                                    pass
                        ranges = []
                        for rn in sorted(r for r, b in res.items() if b < 50):
                            if ranges and rn == ranges[-1][1] + 1:
                                ranges[-1][1] = rn
                            else:
                                ranges.append([rn, rn])
                        data["structure"]["low_ranges"] = [
                            f"{a}–{b}" if a != b else f"{a}" for a, b in ranges[:8]
                        ]
                        data["structure"]["low_residues"] = sum(1 for b in res.values() if b < 50)
                        data["structure"]["model_residues"] = len(res)
                except Exception:
                    pass
        # Expression: Human Protein Atlas (cancer pTPM + normal tissue) via Ensembl gene id
        try:
            ensg = None
            for x in j.get("uniProtKBCrossReferences", []):
                if x.get("database") == "Ensembl":
                    tid = x.get("id", "")
                    if tid.startswith("ENST"):
                        re_ = await client.get(
                            f"https://rest.ensembl.org/lookup/id/{tid.split('.')[0]}",
                            headers={"Content-Type": "application/json"}, timeout=15,
                        )
                        if re_.status_code == 200:
                            ensg = re_.json().get("Parent")
                        break
            if ensg:
                rh = await client.get(f"https://www.proteinatlas.org/{ensg}.json", timeout=25)
                if rh.status_code == 200:
                    hj = rh.json()
                    canc = hj.get("RNA cancer specific pTPM") or {}
                    data["expression_cancer"] = [
                        {"cancer": k, "ptpm": float(v)}
                        for k, v in sorted(canc.items(), key=lambda kv: -float(kv[1]))[:4]
                    ]
                    tiss = hj.get("RNA tissue specific nTPM") or {}
                    data["normal_tissue"] = {
                        "specificity": hj.get("RNA tissue specificity"),
                        "top": [
                            {"tissue": k, "ntpm": float(v)}
                            for k, v in sorted(tiss.items(), key=lambda kv: -float(kv[1]))[:4]
                        ],
                        "enriched_cell_types": (hj.get("RNA tissue cell type enrichment") or [])[:4],
                    }
        except Exception:
            pass
        # Expression: cBioPortal mRNA z-scores (median + % of samples high) in the TCGA cohorts
        try:
            if True:
                rg2 = await client.get(f"https://www.cbioportal.org/api/genes/{gene}", timeout=20)
                entrez2 = rg2.json().get("entrezGeneId") if rg2.status_code == 200 else None
                if entrez2:
                    expr = []
                    for study in ("paad_tcga_pan_can_atlas_2018", "meso_tcga_pan_can_atlas_2018", "ov_tcga_pan_can_atlas_2018"):
                        try:
                            rx = await client.get(
                                f"https://www.cbioportal.org/api/molecular-profiles/{study}_rna_seq_v2_mrna_median_Zscores/molecular-data",
                                params={"sampleListId": f"{study}_all", "entrezGeneId": entrez2},
                                timeout=25,
                            )
                            vals = sorted(float(x["value"]) for x in rx.json())
                            if vals:
                                n = len(vals)
                                median = vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
                                expr.append({
                                    "study": study, "samples": n,
                                    "median_z": round(median, 2),
                                    "pct_high": round(100.0 * sum(1 for v in vals if v > 1) / n, 1),
                                })
                        except Exception:
                            continue
                    if expr:
                        data["expression_cohorts"] = expr
        except Exception:
            pass
        # Experimental structures (RCSB PDB): real measured shapes, if any exist
        try:
            q = {"query": {"type": "terminal", "service": "text",
                           "parameters": {"attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
                                          "operator": "exact_match", "value": acc}},
                 "return_type": "entry",
                 "request_options": {"results_content_type": ["experimental"], "paginate": {"start": 0, "rows": 5}}}
            rp = await client.post("https://search.rcsb.org/rcsbsearch/v2/query?json", json=q, timeout=20)
            if rp.status_code == 200:
                pj = rp.json()
                data["pdb"] = {"count": pj.get("total_count") or 0,
                               "ids": [x.get("identifier") for x in (pj.get("result_set") or [])]}
        except Exception:
            pass
        # Pathways (Reactome): which curated pathways this protein sits in
        try:
            rr2 = await client.get(f"https://reactome.org/ContentService/data/mapping/UniProt/{acc}/pathways", timeout=20)
            if rr2.status_code == 200:
                names = []
                for row in rr2.json():
                    nm = row.get("displayName")
                    if nm and nm not in names:
                        names.append(nm)
                data["reactome"] = names[:8]
        except Exception:
            pass
        # Dependency: DepMap/Project Score gate their data APIs behind a bot check
        # (verified 2026-12-03) — no honest automated route exists; say so, never invent a score.
        if gene in DEPMAP_IDX:
            dm = DEPMAP_IDX[gene]
            data["dependency"] = dm
            data["dependency_note"] = (
                f"CRISPR dependency (DepMap Chronos, {dm.get('release','public release')}): mean score "
                f"{dm['mean']} across {dm['n']} cell lines; {dm['frac_dep']}% of lines score <= -0.5 "
                f"(likely dependent); strongest dependency {dm['min']} in {dm['min_line']}. "
                "Scores at or below -1 are strong dependencies (median of common-essential genes is about -1)."
            )
        else:
            data["dependency"] = None
            data["dependency_note"] = (
                "CRISPR dependency (Chronos/Project Score): DepMap and Sanger CMP gate their data "
                "endpoints behind a bot check, so no verified score can be pulled automatically. "
                "Use the DepMap record link for the manual value."
            )
        # STRING interaction partners (top by combined score)
        try:
            rs = await client.get(
                "https://string-db.org/api/json/network",
                params={"identifiers": gene, "species": 9606, "required_score": 400},
                timeout=20,
            )
            if rs.status_code == 200:
                partners = {}
                for e in rs.json():
                    other = e["preferredName_B"] if e["preferredName_A"] == gene else e["preferredName_A"]
                    if other != gene:
                        partners[other] = max(partners.get(other, 0.0), float(e["score"]))
                data["network"] = [
                    {"gene": g, "score": round(s, 3)}
                    for g, s in sorted(partners.items(), key=lambda kv: -kv[1])[:8]
                ]
        except Exception:
            pass
        # cBioPortal mutation frequencies in named cohorts (real counts, GET API)
        try:
            rg = await client.get(f"https://www.cbioportal.org/api/genes/{gene}", timeout=20)
            if rg.status_code == 200:
                entrez = rg.json().get("entrezGeneId")
                if entrez:
                    cohorts = []
                    for study in (
                        "msk_impact_2017",
                        "paad_tcga_pan_can_atlas_2018",
                        "meso_tcga_pan_can_atlas_2018",
                        "ov_tcga_pan_can_atlas_2018",
                    ):
                        try:
                            rsl = await client.get(
                                f"https://www.cbioportal.org/api/sample-lists/{study}_all", timeout=20
                            )
                            total = rsl.json().get("sampleCount")
                            rm = await client.get(
                                f"https://www.cbioportal.org/api/molecular-profiles/{study}_mutations/mutations",
                                params={"sampleListId": f"{study}_all", "entrezGeneId": entrez},
                                timeout=20,
                            )
                            muts = rm.json()
                            mutated = len({x["sampleId"] for x in muts})
                            if total:
                                cohorts.append({
                                    "study": study,
                                    "profiled": total,
                                    "mutated_samples": mutated,
                                    "pct": round(100.0 * mutated / total, 2),
                                })
                        except Exception:
                            continue
                    if cohorts:
                        data["cohorts"] = cohorts
        except Exception:
            pass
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
    return {
        "status": "prepared",
        "source": "programme_only",
        "result": (
            f"Programme '{req.candidate or req.perturbation}' prepared for {gene}. "
            "Real CellGemma runs happen in the Colab worker via Stage 5 jobs; no stored result is built in for any gene."
        ),
    }


# ---- CellGemma results inbox (notebook -> backend -> website) ----
# v1.9.0: persisted to Firestore when the database exists in the project
# (Cloud Run reaches it via the metadata server identity). Any failure —
# no database, no metadata server (local runs) — falls back to memory only,
# exactly the v1.7/1.8 behaviour. Nothing is ever lost silently on POST:
# the entry always lands in memory for this instance.
RESULTS: list = []
_fs = {"token": None, "project": None, "expires": 0.0}


async def _fs_client():
    now = time.time()
    if _fs["token"] and now < _fs["expires"]:
        return _fs["project"], _fs["token"]
    async with httpx.AsyncClient(trust_env=False, timeout=5) as c:
        hdr = {"Metadata-Flavor": "Google"}
        base = "http://metadata.google.internal/computeMetadata/v1"
        rp = await c.get(f"{base}/project/project-id", headers=hdr)
        rt = await c.get(f"{base}/instance/service-accounts/default/token", headers=hdr)
        _fs["project"] = rp.text.strip()
        _fs["token"] = rt.json()["access_token"]
        _fs["expires"] = now + 3000
        return _fs["project"], _fs["token"]


async def _fs_save(entry: dict):
    try:
        project, token = await _fs_client()
        url = f"https://firestore.googleapis.com/v1/projects/{project}/databases/(default)/documents/cloolab_results"
        body = {"fields": {
            "received": {"integerValue": str(entry["received"])},
            "payload": {"stringValue": json.dumps(entry["result"])},
        }}
        async with httpx.AsyncClient(trust_env=False, timeout=10) as c:
            await c.post(url, json=body, headers={"Authorization": f"Bearer {token}"})
    except Exception:
        pass


async def _fs_load():
    try:
        project, token = await _fs_client()
        url = f"https://firestore.googleapis.com/v1/projects/{project}/databases/(default)/documents:runQuery"
        body = {"structuredQuery": {
            "from": [{"collectionId": "cloolab_results"}],
            "orderBy": [{"field": {"fieldPath": "received"}, "direction": "DESCENDING"}],
            "limit": 20,
        }}
        async with httpx.AsyncClient(trust_env=False, timeout=10) as c:
            r = await c.post(url, json=body, headers={"Authorization": f"Bearer {token}"})
            out = []
            for row in r.json():
                f = (row.get("document") or {}).get("fields") or {}
                if "payload" in f:
                    out.append({
                        "received": int(f["received"]["integerValue"]),
                        "result": json.loads(f["payload"]["stringValue"]),
                    })
            return out
    except Exception:
        return []


@app.post("/api/results")
async def post_result(payload: dict):
    """Receive a prediction result pushed from the Colab notebook or Doraemon."""
    if KILL["killed"]:
        return {"status": "killed", "detail": "Run was killed from the website — result not stored."}
    import time as _t
    entry = {"received": int(_t.time()), "result": payload}
    RESULTS.insert(0, entry)
    del RESULTS[20:]
    await _fs_save(entry)
    return {"status": "stored", "count": len(RESULTS)}


@app.get("/api/results")
async def get_results():
    if not RESULTS:
        stored = await _fs_load()
        if stored:
            RESULTS.extend(stored)
    return {"results": RESULTS}


# ---- Universal experiment job (website -> Colab worker) ----
# The website's Stage 5 sets ONE current job; the Colab worker notebook
# fetches it on Run-all, executes it (any gene, any drugs), and posts the
# results back to /api/results. Persisted to Firestore when available.
DEFAULT_JOB = {
    "type": "drug_screen",
    "watch_gene": "",
    "drugs": [],
    "knockdown_gene": "",
    "cells": [0, 1, 2],
    "updated": 0,
}
JOB_MEM = None


async def _fs_job_save(job: dict):
    try:
        project, token = await _fs_client()
        url = (f"https://firestore.googleapis.com/v1/projects/{project}"
               f"/databases/(default)/documents/cloolab_jobs/current")
        body = {"fields": {"job": {"stringValue": json.dumps(job)},
                           "updated": {"integerValue": str(job.get("updated", 0))}}}
        async with httpx.AsyncClient(trust_env=False, timeout=10) as c:
            await c.patch(url, json=body, headers={"Authorization": f"Bearer {token}"})
    except Exception:
        pass


async def _fs_job_load():
    try:
        project, token = await _fs_client()
        url = (f"https://firestore.googleapis.com/v1/projects/{project}"
               f"/databases/(default)/documents/cloolab_jobs/current")
        async with httpx.AsyncClient(trust_env=False, timeout=10) as c:
            r = await c.get(url, headers={"Authorization": f"Bearer {token}"})
            f = (r.json().get("fields") or {})
            if "job" in f:
                return json.loads(f["job"]["stringValue"])
    except Exception:
        pass
    return None


@app.get("/api/job")
async def get_job():
    global JOB_MEM
    if JOB_MEM is None:
        JOB_MEM = await _fs_job_load() or dict(DEFAULT_JOB)
    return JOB_MEM


@app.post("/api/job")
async def post_job(payload: dict):
    global JOB_MEM
    job = {
        "type": payload.get("type") or "drug_screen",
        "watch_gene": (payload.get("watch_gene") or "").upper(),
        "drugs": payload.get("drugs") or [],
        "knockdown_gene": (payload.get("knockdown_gene") or "").upper(),
        "cells": payload.get("cells") or [0, 1, 2],
        "updated": int(time.time()),
    }
    JOB_MEM = job
    await _fs_job_save(job)
    if KILL["killed"]:
        KILL["killed"] = False
        await _fs_kill_save()
    return {"status": "job_set", "job": job}


SESSION_MEM = None


async def _fs_session_save(sess: dict):
    try:
        project, token = await _fs_client()
        url = (f"https://firestore.googleapis.com/v1/projects/{project}"
               f"/databases/(default)/documents/cloolab_state/session")
        body = {"fields": {"session": {"stringValue": json.dumps(sess)},
                           "updated": {"integerValue": str(sess.get("updated", 0))}}}
        async with httpx.AsyncClient(trust_env=False, timeout=10) as c:
            await c.patch(url, json=body, headers={"Authorization": f"Bearer {token}"})
    except Exception:
        pass


async def _fs_session_load():
    try:
        project, token = await _fs_client()
        url = (f"https://firestore.googleapis.com/v1/projects/{project}"
               f"/databases/(default)/documents/cloolab_state/session")
        async with httpx.AsyncClient(trust_env=False, timeout=10) as c:
            r = await c.get(url, headers={"Authorization": f"Bearer {token}"})
            f = (r.json().get("fields") or {})
            if "session" in f:
                return json.loads(f["session"]["stringValue"])
    except Exception:
        pass
    return None


@app.get("/api/session")
async def get_session():
    global SESSION_MEM
    if SESSION_MEM is None:
        SESSION_MEM = await _fs_session_load() or {}
    return SESSION_MEM


@app.post("/api/session")
async def post_session(payload: dict):
    global SESSION_MEM
    sess = dict(payload or {})
    sess["updated"] = int(time.time())
    SESSION_MEM = sess
    await _fs_session_save(sess)
    return {"status": "session_saved", "updated": sess["updated"]}


# ---- Drug suggestions (Stage 5: Choose the Weapon) ----
# Sources: DGIdb (gene -> known drug interactions, GraphQL) as the primary,
# ChEMBL mechanisms best-effort (may be unreachable from some networks —
# merged only when it answers with JSON). Suggestions are DATABASE facts
# about known interactions, never predictions; Stage 6 tests them.
SUGGEST_CACHE: dict = {}
DEPMAP_IDX: dict = {}
try:
    import os as _os
    _idx_path = _os.path.join(_os.path.dirname(__file__), "depmap_index.json")
    if _os.path.exists(_idx_path):
        with open(_idx_path) as _f:
            DEPMAP_IDX = json.load(_f)
except Exception:
    DEPMAP_IDX = {}
MASTER_KEY_CLASS = ["Panobinostat", "Vorinostat", "Romidepsin",
                    "Decitabine", "Entinostat", "NVP-BHG712"]



def _ext_client(timeout: float):
    """Outbound client honouring the local-test proxy env (unset in production)."""
    _proxy = os.environ.get('CLOOLAB_PROXY') or None
    _verify = os.environ.get('CLOOLAB_INSECURE') != '1'
    return httpx.AsyncClient(trust_env=False, proxy=_proxy, verify=_verify,
                             timeout=timeout, follow_redirects=True)

async def _dgidb(names: list) -> dict:
    q = {"query": "{ genes(names: %s) { nodes { name interactions { interactionScore drug { name approved } interactionTypes { type } } } } }" % json.dumps(names)}
    out = {}
    try:
        async with _ext_client(20) as c:
            r = await c.post("https://dgidb.org/api/graphql", json=q)
            nodes = ((r.json().get("data") or {}).get("genes") or {}).get("nodes") or []
            for node in nodes:
                items = []
                for it in node.get("interactions") or []:
                    drug = it.get("drug") or {}
                    types = [t.get("type") for t in (it.get("interactionTypes") or []) if t.get("type")]
                    items.append({"name": drug.get("name") or "",
                                  "action": ", ".join(types) or "interactor",
                                  "approved": bool(drug.get("approved")),
                                  "score": it.get("interactionScore") or 0,
                                  "source": "DGIdb"})
                items.sort(key=lambda x: -x["score"])
                out[node["name"]] = items
    except Exception:
        pass
    return out


async def _chembl(gene: str) -> list:
    items = []
    try:
        base = "https://www.ebi.ac.uk/chembl/api/data"
        async with _ext_client(8) as c:
            r = await c.get(f"{base}/target/search", params={"q": gene, "format": "json", "limit": 5})
            if not r.text.strip().startswith("{"):
                return []
            targets = (r.json().get("targets") or [])
            tid = None
            for t in targets:
                if t.get("organism") == "Homo sapiens" and t.get("target_type") == "SINGLE PROTEIN":
                    tid = t.get("target_chembl_id"); break
            if not tid:
                return []
            r = await c.get(f"{base}/mechanism", params={"target_chembl_id": tid, "format": "json", "limit": 20})
            if not r.text.strip().startswith("{"):
                return []
            seen = set()
            for m in (r.json().get("mechanisms") or []):
                mid = m.get("parent_molecule_chembl_id") or m.get("molecule_chembl_id")
                if not mid or mid in seen:
                    continue
                seen.add(mid)
                name, smiles, phase = mid, "", 0
                try:
                    rm = await c.get(f"{base}/molecule/{mid}", params={"format": "json"})
                    mj = rm.json()
                    name = mj.get("pref_name") or mid
                    smiles = ((mj.get("molecule_structures") or {}).get("canonical_smiles") or "")
                    phase = mj.get("max_phase") or 0
                except Exception:
                    pass
                items.append({"name": name.title() if name.isupper() else name,
                              "action": (m.get("action_type") or "interactor").lower(),
                              "approved": (phase or 0) >= 4,
                              "score": 0, "source": "ChEMBL", "smiles": smiles})
                if len(items) >= 8:
                    break
    except Exception:
        return items
    return items


@app.get("/api/suggest")
async def suggest(gene: str, goal: str = "lower", partners: str = ""):
    gene = (gene or "").strip().upper()
    goal = goal if goal in ("raise", "lower", "kill") else "lower"
    plist = [x.strip().upper() for x in (partners or "").split(",") if x.strip()][:3]
    key = (gene, goal, ",".join(plist))
    if key in SUGGEST_CACHE and time.time() - SUGGEST_CACHE[key][0] < 3600:
        return SUGGEST_CACHE[key][1]
    names = [gene] + [x for x in plist if x != gene]
    dg = await _dgidb(names)
    ch = await _chembl(gene)
    prefer = {"raise": ("agonist", "activator", "binder", "modulator"),
              "lower": ("inhibitor", "antagonist", "blocker", "degrader"),
              "kill": ("inhibitor", "antagonist", "blocker", "degrader", "binder")}[goal]

    def shape(items, via):
        good = [i for i in items if any(p in i["action"] for p in prefer)]
        note = ""
        if items and not good:
            good, note = items, "no goal-specific action known — showing all interactors"
        return {"via": via, "items": good[:10], "note": note}

    # Open Targets: drugs already in clinical development for this target
    ot_items = []
    try:
        async with _ext_client(15) as c:
            ru = await c.get(f"https://rest.uniprot.org/uniprotkb/search",
                             params={"query": f"gene:{gene} AND organism_id:9606 AND reviewed:true",
                                     "fields": "accession,xref_ensembl", "format": "json", "size": 1})
            ensg = None
            for res in (ru.json().get("results") or []):
                for xr in (res.get("uniProtKBCrossReferences") or []):
                    if xr.get("database") == "Ensembl":
                        for prop in (xr.get("properties") or []):
                            if prop.get("key") == "GeneId":
                                ensg = prop.get("value", "").split(".")[0]
                        if ensg:
                            break
                if ensg:
                    break
            if ensg:
                gql = {"query": '{ target(ensemblId: "%s") { drugAndClinicalCandidates { rows { drug { name } maxClinicalStage } } } }' % ensg}
                ro = await c.post("https://api.platform.opentargets.org/api/v4/graphql", json=gql)
                rows = (((ro.json().get("data") or {}).get("target") or {}).get("drugAndClinicalCandidates") or {}).get("rows") or []
                for row in rows:
                    stage = (row.get("maxClinicalStage") or "").replace("_", " ")
                    ot_items.append({"name": (row.get("drug") or {}).get("name") or "",
                                     "action": "clinical candidate · " + stage,
                                     "approved": stage in ("PHASE 4", "APPROVED"),
                                     "score": 0, "source": "Open Targets"})
    except Exception:
        ot_items = []
    groups = []
    if ot_items:
        groups.append({"via": "clinical pipeline — already in trials for this target (Open Targets)",
                       "items": ot_items[:10], "note": ""})
    merged = list(dg.get(gene) or [])
    known = {i["name"].lower() for i in merged}
    for i in ch:
        if i["name"].lower() not in known:
            merged.append(i)
    if merged:
        groups.append(shape(merged, gene + " itself"))
    for pn in plist:
        if dg.get(pn):
            groups.append(shape(dg[pn], "teammate " + pn))
    if goal == "raise":
        groups.append({"via": "master-key class (epigenetic — opens silenced genes generally)",
                       "items": [{"name": n, "action": "epigenetic opener", "approved": n in ("Panobinostat", "Vorinostat", "Romidepsin", "Decitabine"), "score": 0, "source": "class"} for n in MASTER_KEY_CLASS],
                       "note": ""})
    out = {"gene": gene, "goal": goal, "groups": groups,
           "sources_ok": {"dgidb": bool(dg), "chembl": bool(ch)}}
    SUGGEST_CACHE[key] = (time.time(), out)
    return out


# ---- Chart generator (SVG figures from results) ----
# Diverging bar chart per result + a screen dot-plot. Pure string-built
# SVG: no plotting dependency, tiny files, drops into the paper pack.
import re as _re
from xml.sax.saxutils import escape as _xe


def _svg_wrap(w, h, inner, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<rect width="{w}" height="{h}" rx="10" fill="#171b21"/>'
            f'<text x="16" y="24" fill="#eef4f8" font-family="sans-serif" font-size="13" font-weight="bold">{_xe(title)}</text>'
            f'{inner}</svg>')


def _chart_bars(result: dict) -> str:
    up = sorted([x for x in (result.get("top_up") or []) if isinstance(x, dict)], key=lambda x: -abs(x.get("lfc", 0)))[:8]
    dn = sorted([x for x in (result.get("top_down") or []) if isinstance(x, dict)], key=lambda x: -abs(x.get("lfc", 0)))[:8]
    rows = [(x, 1) for x in sorted(up, key=lambda x: -x.get("lfc", 0))] + [(x, -1) for x in sorted(dn, key=lambda x: x.get("lfc", 0))]
    W, rowh, top = 780, 22, 44
    H = top + max(1, len(rows)) * rowh + 26
    cx = W // 2
    scale = max([abs(x.get("lfc", 0)) for x, _ in rows] + [0.1])
    parts = [f'<line x1="{cx}" y1="{top - 6}" x2="{cx}" y2="{H - 20}" stroke="#5c6672" stroke-width="1"/>']
    for i, (x, side) in enumerate(rows):
        y = top + i * rowh
        v = x.get("lfc", 0)
        bw = max(2, int(abs(v) / scale * (cx - 150)))
        if side > 0:
            parts.append(f'<rect x="{cx}" y="{y + 3}" width="{bw}" height="{rowh - 7}" fill="#38c8ff"/>')
            parts.append(f'<text x="{cx + bw + 6}" y="{y + rowh - 7}" fill="#eef4f8" font-family="sans-serif" font-size="11">{_xe(str(x.get("gene","")))} {v:+.2f}</text>')
        else:
            parts.append(f'<rect x="{cx - bw}" y="{y + 3}" width="{bw}" height="{rowh - 7}" fill="#f08c5a"/>')
            parts.append(f'<text x="{cx - bw - 6}" y="{y + rowh - 7}" fill="#eef4f8" font-family="sans-serif" font-size="11" text-anchor="end">{_xe(str(x.get("gene","")))} {v:+.2f}</text>')
    if not rows:
        parts.append(f'<text x="16" y="{top + 16}" fill="#eef4f8" font-family="sans-serif" font-size="12">No gene-level movers in this result.</text>')
    parts.append(f'<text x="16" y="{H - 6}" fill="#9aa7b4" font-family="sans-serif" font-size="10">PREDICTED — CellGemma, unverified. Bar length = predicted log-fold change.</text>')
    title = (result.get("perturbation") or "Perturbation")[:88]
    return _svg_wrap(W, H, "".join(parts), title)


def _chart_screen(gene: str) -> str:
    pts = []
    for e in RESULTS:
        r = e.get("result") or {}
        m = _re.search(r"mean predicted change ([+-]?[0-9.]+)", r.get("verdict") or "")
        if not m:
            continue
        label = (r.get("perturbation") or "").split(" (")[0].split(" — ")[0][:44]
        pts.append((label, float(m.group(1))))
    pts.sort(key=lambda t: -t[1])
    W, rowh, top, labw = 780, 24, 44, 300
    H = top + max(1, len(pts)) * rowh + 26
    zx = labw + 40
    span = W - zx - 90
    scale = max([abs(v) for _, v in pts] + [0.05])
    parts = [f'<line x1="{zx}" y1="{top - 6}" x2="{zx}" y2="{H - 20}" stroke="#5c6672" stroke-width="1"/>']
    for i, (label, v) in enumerate(pts):
        y = top + i * rowh + rowh // 2
        x = zx + int(v / scale * span)
        parts.append(f'<text x="{labw}" y="{y + 4}" fill="#eef4f8" font-family="sans-serif" font-size="11" text-anchor="end">{_xe(label)}</text>')
        parts.append(f'<line x1="{zx}" y1="{y}" x2="{x}" y2="{y}" stroke="#39424e" stroke-width="1"/>')
        parts.append(f'<circle cx="{x}" cy="{y}" r="5" fill="#38c8ff"/>')
        parts.append(f'<text x="{x + (10 if v >= 0 else -10)}" y="{y + 4}" fill="#eef4f8" font-family="sans-serif" font-size="11" text-anchor="{"start" if v >= 0 else "end"}">{v:+.3f}</text>')
    if not pts:
        parts.append(f'<text x="16" y="{top + 16}" fill="#eef4f8" font-family="sans-serif" font-size="12">No screen results with a watch-gene value yet.</text>')
    parts.append(f'<text x="16" y="{H - 6}" fill="#9aa7b4" font-family="sans-serif" font-size="10">PREDICTED — CellGemma, unverified. Dot = mean predicted change of the watch gene.</text>')
    return _svg_wrap(W, H, "".join(parts), f"{gene or 'Watch gene'} — screen summary")


@app.get("/api/chart/result/{idx}.svg")
async def chart_result(idx: int):
    from fastapi.responses import Response
    if idx < 0 or idx >= len(RESULTS):
        return Response("no such result", status_code=404, media_type="text/plain")
    return Response(_chart_bars(RESULTS[idx].get("result") or {}), media_type="image/svg+xml")


@app.get("/api/chart/screen.svg")
async def chart_screen(gene: str = ""):
    from fastapi.responses import Response
    g = gene or ((SESSION_MEM or {}).get("gene") or (JOB_MEM or {}).get("watch_gene") or "")
    return Response(_chart_screen(g.upper()), media_type="image/svg+xml")


# ---- Paper Pack (the bridge to cs paper) ----
# GET /api/paperpack builds a Markdown pack from the live session + job +
# inbox results + a Europe PMC literature strip. Honesty labels travel
# with every fact; literature is TO READ, never cited, until Lucas reads it.
async def _europepmc(query: str, rows: int = 6) -> list:
    out = []
    try:
        async with _ext_client(20) as c:
            r = await c.get("https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                            params={"query": query, "format": "json", "resultType": "core",
                                    "pageSize": rows, "sort": "P_PDATE_D desc"})
            for it in ((r.json().get("resultList") or {}).get("result") or []):
                jr = ((it.get("journalInfo") or {}).get("journal") or {}).get("title") or ""
                out.append({"title": _re.sub(r"<[^>]+>", "", it.get("title") or ""), "journal": jr,
                            "year": it.get("pubYear") or "",
                            "pmid": it.get("pmid") or "", "doi": it.get("doi") or ""})
    except Exception:
        pass
    return out


@app.get("/api/paperpack")
async def paperpack(gene: str = "", parts: str = "", request: Request = None):
    want = {x.strip() for x in parts.split(",") if x.strip()} or {"question", "evidence", "weapon", "results", "figures", "lit", "validation", "labels"}
    base = (str(request.base_url) if request is not None else "https://cloolab-oncology-188864734457.asia-northeast1.run.app/")
    sess = SESSION_MEM or {}
    spec = sess.get("spec") or {}
    gene = (gene or sess.get("gene") or (JOB_MEM or {}).get("watch_gene") or "").upper()
    job = JOB_MEM or {}
    lines = []
    lines.append(f"# PAPER PACK — {gene or 'UNSPECIFIED GENE'}")
    lines.append(f"Generated {time.strftime('%Y-%m-%d %H:%M JST', time.gmtime(time.time() + 9 * 3600))} · ClooLab Oncology · RESEARCH USE ONLY")
    lines.append("")
    if "question" in want:
        lines.append("## Research question")
        lines.append(sess.get("question") or "(no question recorded in the session)")
        lines.append("")
    if "evidence" in want:
        lines.append("## Specimen and database evidence — label: DATABASE")
        if spec:
            lines.append(f"- Identity: {spec.get('gene','')} ({spec.get('accession','')}) — {spec.get('name','')}; {spec.get('length','')} aa; {spec.get('organism','')}. Source: UniProt.")
            if spec.get("function"):
                lines.append(f"- Function: {spec['function']}")
            st = spec.get("structure") or {}
            if st:
                lines.append(f"- Structure (AlphaFold, PREDICTED shape): mean pLDDT {st.get('plddt','')}; low-confidence ranges (pLDDT<50): {', '.join(st.get('low_ranges') or []) or 'none'}.")
            if spec.get("pdb"):
                lines.append(f"- Experimental structures (RCSB PDB, DATABASE): {spec['pdb'].get('count')} entries — {', '.join(spec['pdb'].get('ids') or [])}.")
            if spec.get("network"):
                lines.append("- Interaction partners (STRING, DATABASE): " + ", ".join(f"{x['gene']} {x['score']}" for x in spec["network"]) + ".")
            if spec.get("reactome"):
                lines.append("- Pathways (Reactome, DATABASE): " + " · ".join(spec["reactome"]) + ".")
            if spec.get("cohorts"):
                lines.append("- Mutation cohorts (cBioPortal, DATABASE): " + " · ".join(
                    f"{c.get('study','')}: {c.get('mutated_samples','')}/{c.get('profiled','')} ({c.get('pct','')}%)" for c in spec["cohorts"]) + ".")
            if spec.get("expression_cancer"):
                lines.append("- Cancer expression (Human Protein Atlas, DATABASE): " + " · ".join(
                    f"{x.get('cancer','')} {x.get('ptpm','')} pTPM" for x in spec["expression_cancer"][:5]) + ".")
            if spec.get("dependency"):
                d = spec["dependency"]
                lines.append(f"- Dependency (DepMap Chronos, DATABASE, {d.get('release','')}): mean {d['mean']} across {d['n']} lines; {d['frac_dep']}% dependent; strongest {d['min']} in {d['min_line']}.")
        else:
            lines.append("(no specimen run in the current session — run Stages 1-4 first for a complete pack)")
        lines.append("")
    if "weapon" in want:
        lines.append("## Weapon choice")
        weapon = ((sess.get("report") or {}).get("weapon") or "")
        lines.append(weapon if weapon else f"Job on record: type {job.get('type','—')}, watch gene {job.get('watch_gene','—')}, drugs {[d.get('name') for d in (job.get('drugs') or [])] or '—'}, knockdown {job.get('knockdown_gene','—')}.")
        lines.append("")
    if "results" in want:
        lines.append("## Perturbation results — label: PREDICTED (CellGemma, unverified)")
        if RESULTS:
            lines.append("| Perturbation | Cell line | Verdict (includes the watch-gene change) | Top up | Top down |")
            lines.append("|---|---|---|---|---|")
            for e in RESULTS:
                r = e.get("result") or {}
                up = ", ".join(f"{x.get('gene','')} {x.get('lfc','')}" for x in (r.get("top_up") or [])[:4])
                dn = ", ".join(f"{x.get('gene','')} {x.get('lfc','')}" for x in (r.get("top_down") or [])[:4])
                lines.append(f"| {r.get('perturbation','')} | {r.get('cell_line','')} | {r.get('verdict','')} | {up} | {dn} |")
            lines.append("")
            lines.append("Full gene-level detail for the newest result is in the lab inbox; top movers are recorded in the project file.")
        else:
            lines.append("(no perturbation results in the inbox yet)")
        lines.append("")
    if "figures" in want:
        lines.append("## Figures")
        acc = spec.get("accession") or ""
        if acc:
            lines.append(f"- Fig. 1 — Interaction network (STRING): https://string-db.org/api/image/network?identifiers={gene}%0d{acc}&species=9606")
        if RESULTS:
            lines.append(f"- Fig. 2 — Screen summary (watch-gene change by perturbation, PREDICTED): {base}api/chart/screen.svg?gene={gene}")
            lines.append(f"- Fig. 3 — Latest result, top movers (PREDICTED): {base}api/chart/result/0.svg")
        if not acc and not RESULTS:
            lines.append("(no figures yet — run a specimen and/or a perturbation first)")
        lines.append("")
    if "lit" in want:
        lines.append("## Literature strip — label: TO READ (gathered, not cited; cite only after reading)")
        queries = [gene] if gene else []
        for d in (job.get("drugs") or [])[:3]:
            if d.get("name"):
                queries.append(f"{gene} {d['name']}")
        seen = set()
        any_lit = False
        for q in queries:
            for it in await _europepmc(q):
                key = it["title"].lower()
                if key in seen or not it["title"]:
                    continue
                seen.add(key)
                any_lit = True
                ref = f"PMID {it['pmid']}" if it["pmid"] else (f"DOI {it['doi']}" if it["doi"] else "")
                lines.append(f"- [{it['year']}] {it['title']} — {it['journal']}. {ref}")
        if not any_lit:
            lines.append("(literature service unreachable or no hits at pack time — gather manually before writing)")
        lines.append("")
    if "validation" in want:
        lines.append("## Validation plan (next wet-lab test)")
        lines.append(f"- Confirm the predicted change at the protein level (e.g. surface {gene or 'target'} by flow cytometry) in a relevant cell line before any functional assay.")
        lines.append("- Compare against a vehicle control and a positive control; pre-register the readout and threshold.")
        lines.append("")
    if "labels" in want:
        lines.append("## Honesty labels")
        lines.append("DATABASE = retrieved from a named public database (source + retrieval date above). PREDICTED = CellGemma in-silico output, hypothesis-generating only, never a finding. Nothing in this pack is clinical evidence.")
    md = "\n".join(lines)
    from fastapi.responses import PlainTextResponse
    return PlainTextResponse(md, media_type="text/markdown")


@app.get("/api/paperpack.pdf")
async def paperpack_pdf(gene: str = "", parts: str = ""):
    """The same pack as a printable PDF (reportlab; text + results table)."""
    resp = await paperpack(gene=gene, parts=parts)
    md = resp.body.decode("utf-8")
    from io import BytesIO
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib import colors
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                            title=f"Paper Pack — {gene or 'run'}", author="ClooLab Oncology")
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body2", parent=ss["BodyText"], fontSize=9.5, leading=13.5)
    story = []
    table_rows = []
    def flush_table():
        if table_rows:
            t = Table(table_rows, repeatRows=1, hAlign="LEFT")
            t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 7.5), ("LEADING", (0, 0), (-1, -1), 9.5),
                                   ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                                   ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            story.append(t)
            story.append(Spacer(1, 6))
            table_rows.clear()
    import html as _html
    for raw in md.split("\n"):
        line = raw.rstrip()
        if line.startswith("|") and line.endswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            table_rows.append([Paragraph(_html.escape(c), body) for c in cells])
            continue
        flush_table()
        if line.startswith("# "):
            story.append(Paragraph(_html.escape(line[2:]), ss["Title"]))
        elif line.startswith("## "):
            story.append(Spacer(1, 6))
            story.append(Paragraph(_html.escape(line[3:]), ss["Heading2"]))
        elif line.startswith("- "):
            story.append(Paragraph("• " + _html.escape(line[2:]), body))
        elif line.strip():
            story.append(Paragraph(_html.escape(line), body))
    flush_table()
    doc.build(story)
    from fastapi.responses import Response
    return Response(buf.getvalue(), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="paper-pack-{gene or 'run'}.pdf"'})


# ---- Kill switch + protected archive ----
# POST /api/kill stops every run: the page aborts its own work, the Colab
# worker polls /api/killswitch between steps and stops, and late results
# are refused. Modes: save (data stays), protect (copy into the archive,
# then clear the workspace), delete (wipe session + results + job).
KILL = {"killed": False, "at": 0}
ARCHIVE: list = []


async def _fs_doc_patch(collection: str, doc: str, field: str, value: str, ts: int):
    try:
        project, token = await _fs_client()
        url = (f"https://firestore.googleapis.com/v1/projects/{project}"
               f"/databases/(default)/documents/{collection}/{doc}")
        body = {"fields": {field: {"stringValue": value},
                           "updated": {"integerValue": str(ts)}}}
        async with httpx.AsyncClient(trust_env=False, timeout=10) as c:
            await c.patch(url, json=body, headers={"Authorization": f"Bearer {token}"})
    except Exception:
        pass


async def _fs_doc_get(collection: str, doc: str, field: str):
    try:
        project, token = await _fs_client()
        url = (f"https://firestore.googleapis.com/v1/projects/{project}"
               f"/databases/(default)/documents/{collection}/{doc}")
        async with httpx.AsyncClient(trust_env=False, timeout=10) as c:
            r = await c.get(url, headers={"Authorization": f"Bearer {token}"})
            f = (r.json().get("fields") or {})
            if field in f:
                return json.loads(f[field]["stringValue"])
    except Exception:
        pass
    return None


async def _fs_doc_delete(collection: str, doc: str):
    try:
        project, token = await _fs_client()
        url = (f"https://firestore.googleapis.com/v1/projects/{project}"
               f"/databases/(default)/documents/{collection}/{doc}")
        async with httpx.AsyncClient(trust_env=False, timeout=10) as c:
            await c.delete(url, headers={"Authorization": f"Bearer {token}"})
    except Exception:
        pass


async def _fs_kill_save():
    await _fs_doc_patch("cloolab_state", "killswitch", "state",
                        json.dumps(KILL), int(KILL.get("at") or time.time()))


async def _fs_results_clear():
    try:
        project, token = await _fs_client()
        base = f"https://firestore.googleapis.com/v1/projects/{project}/databases/(default)/documents"
        q = {"structuredQuery": {"from": [{"collectionId": "cloolab_results"}],
                                 "select": {"fields": [{"fieldPath": "__name__"}]}, "limit": 100}}
        async with httpx.AsyncClient(trust_env=False, timeout=15) as c:
            r = await c.post(base + ":runQuery", json=q, headers={"Authorization": f"Bearer {token}"})
            for row in r.json():
                name = ((row.get("document") or {}).get("name") or "")
                if name:
                    doc_id = name.rsplit("/", 1)[-1]
                    await c.delete(f"{base}/cloolab_results/{doc_id}",
                                   headers={"Authorization": f"Bearer {token}"})
    except Exception:
        pass


async def _archive_load():
    global ARCHIVE
    if not ARCHIVE:
        stored = await _fs_doc_get("cloolab_state", "archive", "entries")
        if stored:
            ARCHIVE = stored
    return ARCHIVE


@app.get("/api/killswitch")
async def get_killswitch():
    arch = await _archive_load()
    return {"killed": KILL["killed"], "at": KILL["at"], "protected_runs": len(arch)}


@app.get("/api/archive")
async def get_archive():
    return {"archive": await _archive_load()}


@app.post("/api/archive/restore")
async def restore_archive_entry(payload: dict):
    global SESSION_MEM, JOB_MEM
    arch = await _archive_load()
    try:
        idx = int((payload or {}).get("index"))
    except Exception:
        idx = -1
    if not (0 <= idx < len(arch)):
        return {"status": "not_found"}
    entry = arch[idx]
    SESSION_MEM = dict(entry.get("session") or {})
    SESSION_MEM["updated"] = int(time.time())
    await _fs_session_save(SESSION_MEM)
    if entry.get("job"):
        JOB_MEM = dict(entry["job"])
        await _fs_job_save(JOB_MEM)
    have = {e["received"] for e in RESULTS}
    for e in reversed(entry.get("results") or []):
        if e.get("received") not in have:
            RESULTS.insert(0, e)
            await _fs_save(e)
    del RESULTS[20:]
    return {"status": "restored", "session": SESSION_MEM, "job": JOB_MEM}


@app.post("/api/archive/delete")
async def delete_archive_entry(payload: dict):
    arch = await _archive_load()
    try:
        idx = int((payload or {}).get("index"))
    except Exception:
        idx = -1
    if 0 <= idx < len(arch):
        removed = arch.pop(idx)
        ARCHIVE.clear()
        ARCHIVE.extend(arch)
        await _fs_doc_patch("cloolab_state", "archive", "entries",
                            json.dumps(ARCHIVE), int(time.time()))
        return {"status": "deleted", "removed_at": removed.get("saved_at"),
                "protected_runs": len(ARCHIVE)}
    return {"status": "not_found", "protected_runs": len(ARCHIVE)}


@app.post("/api/kill")
async def post_kill(payload: dict):
    global SESSION_MEM, JOB_MEM
    mode = (payload or {}).get("mode") or "save"
    if mode not in ("save", "protect", "delete", "end"):
        mode = "save"
    KILL["killed"] = True
    KILL["at"] = int(time.time())
    await _fs_kill_save()
    archived = False
    if mode in ("save", "protect", "end"):
        arch = await _archive_load()
        entry = {"saved_at": int(time.time()),
                 "kind": "protected" if mode == "protect" else "saved",
                 "session": SESSION_MEM or {},
                 "results": list(RESULTS),
                 "job": JOB_MEM or {}}
        new_arch = [entry] + list(arch)
        del new_arch[25:]
        ARCHIVE.clear()
        ARCHIVE.extend(new_arch)
        await _fs_doc_patch("cloolab_state", "archive", "entries",
                            json.dumps(ARCHIVE), int(time.time()))
        archived = True
    if mode in ("protect", "delete", "end"):
        RESULTS.clear()
        await _fs_results_clear()
        SESSION_MEM = {}
        await _fs_doc_delete("cloolab_state", "session")
        JOB_MEM = dict(DEFAULT_JOB)
        await _fs_job_save(JOB_MEM)
    return {"status": "killed", "mode": mode, "archived": archived,
            "protected_runs": len(ARCHIVE)}


@app.get("/")
async def index():
    return FileResponse(BASE / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/index.html")
async def index_html():
    return FileResponse(BASE / "index.html", headers={"Cache-Control": "no-store"})
