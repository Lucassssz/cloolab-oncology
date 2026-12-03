"""ClooLab CellGemma GPU service.

Runs Google DeepMind's CellGemma (google/cellgemma-e4b) on a Cloud Run GPU
(NVIDIA L4, 24 GB — the model needs ~18 GB in bf16) and exposes the official
two-stage inference recipe from https://gemma.ai/models/cellgemma/inference/ :

  Stage 1  CellGemma generates ranked residual genes (+GENE up / -GENE down)
  Stage 2  the dataset ExpressionDecoder (tahoe for drugs, k562 for CRISPR
           knockdowns) converts ranks into continuous expression / LFC

Endpoints:
  GET  /health
  GET  /datasets
  POST /predict/drug       {drug_name, smiles, concentration_um, dataset, cell_idx, max_new_tokens}
  POST /predict/knockdown  {gene, dataset, cell_idx, max_new_tokens}

Research use only — predictions are not experimental results.
"""
import json
import os
import threading
import time

import numpy as np
import safetensors.torch
import torch
from fastapi import FastAPI, HTTPException
from huggingface_hub import hf_hub_download
from pydantic import BaseModel
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "google/cellgemma-e4b"
DECODER_DATASETS = ["tahoe", "k562"]

PROMPT_INSTRUCTION = (
    "Examine how the single-cell sample, captured in 'Source:', responds"
    " transcriptionally to the perturbation under the stated experimental"
    " conditions. You are given the dataset-wide average prediction in 'Mean"
    " Global prediction:' and you need to predict the residual from that mean"
    " to the true final expression."
)
_MEAN_GLOBAL_TASK_ONE_HOT = [0.0] * 7 + [1.0]

state = {"ready": False, "error": None, "gpu": None, "started": time.time()}
tokenizer = None
model = None
controls_data = {}
kg_sentences = {}
decoders = {}  # name -> (decoder, mean_deltas)


def load_hf_json(filename, repo_id=MODEL_ID):
    with open(hf_hub_download(repo_id, filename), encoding="utf-8") as f:
        return json.load(f)


class ExpressionDecoder(nn.Module):
    """MLP that reconstructs expression deltas (official architecture)."""

    def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features, control_expression):
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_decoder(name):
    cfg = load_hf_json(f"decoders/{name}/config.json")
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors")
    decoder.load_state_dict(safetensors.torch.load_file(weights))
    mean_deltas = load_hf_json(f"decoders/{name}/mean_delta_global.json")
    return decoder.eval(), mean_deltas


def load_all():
    global tokenizer, model, controls_data, kg_sentences
    try:
        state["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, device_map="auto", dtype=torch.bfloat16
        ).eval()
        controls_data = load_hf_json("controls_sample.json")
        kg_sentences = load_hf_json("kg_sentences.json")
        for name in DECODER_DATASETS:
            try:
                decoders[name] = load_decoder(name)
            except Exception as e:  # a missing decoder must not kill the service
                print(f"decoder {name} failed: {e}")
        state["ready"] = True
    except Exception as e:
        state["error"] = str(e)
        print(f"load failed: {e}")


def load_control_cell(dataset, cell_idx, mean_deltas):
    controls = controls_data[dataset]
    genes = [g.upper() for g in controls["genes"]]
    ctrl_expr = np.array(controls["cells"][cell_idx]["expression"], dtype=np.float32)
    md = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([md[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)
    return genes, ctrl_expr, baseline


def build_source_sentence(expr, gene_names, top_k=1000):
    ranked = [gene_names[i] for i in np.argsort(expr)[::-1] if expr[i] > 0]
    return " ".join(ranked[:top_k])


def build_prompt(perturbation_text, gene_names, ctrl_expr, baseline):
    return (
        f"{PROMPT_INSTRUCTION}\n\n"
        f"{perturbation_text}\n\n"
        f"Source: {build_source_sentence(ctrl_expr, gene_names)}\n\n"
        f"Mean Global prediction: {build_source_sentence(baseline, gene_names)}\n"
        "Target: "
    )


def generate(prompt, temperature=0.7, max_new_tokens=512):
    inputs = tokenizer(
        f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n",
        return_tensors="pt",
        add_special_tokens=False,
    ).to(model.device)
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=[tokenizer.eos_token_id, eot_id],
        )
    gen = outputs[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


def parse_output(sentence, gene_to_idx):
    tokens = sentence.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    return [g for g in up if g in gene_to_idx], [g for g in down if g in gene_to_idx]


def reconstruct(response_text, gene_names, ctrl_expr, baseline, decoder):
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    up, down = parse_output(response_text, gene_to_idx)
    residual_vec = np.zeros_like(baseline)
    if up or down:
        features, ctrl_vals, indices = [], [], []
        for is_up, genes in ((1.0, up), (0.0, down)):
            for rank, gene in enumerate(genes):
                idx = gene_to_idx[gene]
                features.append([is_up, float(rank), float(len(up)), float(len(down))] + _MEAN_GLOBAL_TASK_ONE_HOT)
                ctrl_vals.append(baseline[idx])
                indices.append(idx)
        with torch.no_grad():
            deltas = decoder(
                torch.tensor(features, dtype=torch.float32),
                torch.tensor(ctrl_vals, dtype=torch.float32),
            )
        residual_vec[indices] = deltas.cpu().numpy().flatten()
    predicted_expr = baseline + residual_vec
    return predicted_expr, predicted_expr - ctrl_expr, up, down


def run_prediction(dataset, cell_idx, perturbation_text, max_new_tokens):
    if dataset not in decoders:
        raise HTTPException(400, f"Dataset '{dataset}' decoder not loaded. Available: {sorted(decoders)}")
    if dataset not in controls_data:
        raise HTTPException(400, f"No control cells for dataset '{dataset}'.")
    cells = controls_data[dataset]["cells"]
    if cell_idx < 0 or cell_idx >= len(cells):
        raise HTTPException(400, f"cell_idx {cell_idx} out of range (0..{len(cells)-1}).")
    decoder, mean_deltas = decoders[dataset]
    genes, ctrl_expr, baseline = load_control_cell(dataset, cell_idx, mean_deltas)
    prompt = build_prompt(perturbation_text, genes, ctrl_expr, baseline)
    t0 = time.time()
    response = generate(prompt, max_new_tokens=max_new_tokens)
    _, lfc, up, down = reconstruct(response, genes, ctrl_expr, baseline, decoder)
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    top_up = [{"gene": g, "lfc": round(float(lfc[gene_to_idx[g]]), 3)} for g in up[:25]]
    top_down = [{"gene": g, "lfc": round(float(lfc[gene_to_idx[g]]), 3)} for g in down[:25]]
    target = None
    return {
        "dataset": dataset,
        "cell_idx": cell_idx,
        "seconds": round(time.time() - t0, 1),
        "n_up": len(up),
        "n_down": len(down),
        "top_up": top_up,
        "top_down": top_down,
        "raw_response": response[:2000],
        "note": "CellGemma prediction (research use only) — not an experimental result.",
    }


app = FastAPI(title="ClooLab CellGemma GPU", version="1.0.0")


@app.on_event("startup")
def _startup():
    threading.Thread(target=load_all, daemon=True).start()


@app.get("/health")
def health():
    return {
        "service": "cloolab-cellgemma",
        "ready": state["ready"],
        "error": state["error"],
        "gpu": state["gpu"] or (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
        "model": MODEL_ID,
        "decoders": sorted(decoders),
        "uptime_s": int(time.time() - state["started"]),
    }


@app.get("/datasets")
def datasets():
    if not state["ready"]:
        raise HTTPException(503, state["error"] or "Model still loading.")
    return {k: {"n_cells": len(v["cells"]), "n_genes": len(v["genes"])} for k, v in controls_data.items()}


class DrugRequest(BaseModel):
    drug_name: str
    smiles: str
    concentration_um: float = 1.0
    dataset: str = "tahoe"
    cell_idx: int = 0
    max_new_tokens: int = 512


class KnockdownRequest(BaseModel):
    gene: str
    dataset: str = "k562"
    cell_idx: int = 0
    max_new_tokens: int = 512


@app.post("/predict/drug")
def predict_drug(req: DrugRequest):
    if not state["ready"]:
        raise HTTPException(503, state["error"] or "Model still loading — try again shortly.")
    text = (
        f"Drug name: {req.drug_name}\n"
        f"Drug SMILES: {req.smiles}\n"
        f"Concentration: {req.concentration_um} uM"
    )
    out = run_prediction(req.dataset, req.cell_idx, text, req.max_new_tokens)
    out["perturbation"] = {"type": "drug", "name": req.drug_name, "concentration_um": req.concentration_um}
    return out


@app.post("/predict/knockdown")
def predict_knockdown(req: KnockdownRequest):
    if not state["ready"]:
        raise HTTPException(503, state["error"] or "Model still loading — try again shortly.")
    gene = req.gene.strip().upper()
    if gene not in kg_sentences:
        raise HTTPException(404, f"No knowledge-graph sentence for gene '{gene}' in the CellGemma repository.")
    text = f"Gene knockdown: {kg_sentences[gene].strip()}"
    out = run_prediction(req.dataset, req.cell_idx, text, req.max_new_tokens)
    out["perturbation"] = {"type": "knockdown", "gene": gene}
    # surface the target gene's own predicted change when present
    return out
