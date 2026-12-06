"""Checkpoint report (2026-11-29): one page that answers, per checkpoint of a checkpoint sweep - especially the
'checkpoint tester' (Eric_Krea2/sweep_tests/checkpoint_tester) - what it is best at, whether it is worth keeping,
its best settings, how it takes LoRAs, whether it follows prompts and whether it needs the turbo distill delta.

Sources, all already recorded: the sweep manifest (each cell's settings and checkpoint), the vision check
(adherence 0-100 and flags per cell), your stars, the image metrics, and the CSD style pairs (LoRA cell vs its
no-LoRA reference). Prompt categories come from the tester's prompt_categories.json. Everything is read-only.
"""
import json
import math
import os
import re
import sqlite3
from collections import defaultdict
from statistics import mean
from typing import Any, Dict, List, Optional

REF = {"s1_sampler": "lcm_hybrid2", "sigma_profile": "OPT-DEIS12", "s1_steps": 10, "s1_eta": 0.05}
BASE_HINT = ("krea2_turbo_bf16", "krea2_turbo.")
NOT_FLAWS = {"follows the prompt", "ignores the prompt"}


def _ckpt(cell, manifest) -> str:
    own = str((cell.get("overrides") or {}).get("checkpoint") or "")
    return os.path.splitext(os.path.basename(own.replace("\\", "/")))[0] if own else str(manifest.get("checkpoint") or "")


def block(ov: Dict[str, Any]) -> str:
    """Which test a cell belongs to (the tester's blocks)."""
    stack = str(ov.get("lora_stack") or "")
    if stack:
        return "D" if "distill" in stack.lower() else "C"
    if ov.get("distilled_shift") == "manual":
        return "B2"
    if ov.get("cond_rebalance"):
        return "B4"
    if "s1_eta" in ov and float(ov.get("s1_eta")) != REF["s1_eta"]:
        return "B3"
    recipe = (ov.get("s1_sampler"), ov.get("sigma_profile") or ov.get("s1_schedule"), ov.get("s1_steps"))
    if recipe != (REF["s1_sampler"], REF["sigma_profile"], REF["s1_steps"]):
        return "B1"
    return "A"


def group_key(ov: Dict[str, Any], seed) -> str:
    return json.dumps({k: v for k, v in sorted(ov.items()) if k != "checkpoint"} | {"_seed": seed}, sort_keys=True,
                      default=str)


def recipe_name(ov):
    return f"{ov.get('s1_sampler')} / {ov.get('sigma_profile') or ov.get('s1_schedule')} / {ov.get('s1_steps')} steps"


def _categories(folder: str) -> Dict[str, str]:
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(folder))))       # ComfyUI
    p = os.path.join(root, "custom_nodes", "Eric_Krea2", "sweep_tests", "checkpoint_tester", "prompt_categories.json")
    try:
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def _avg(xs):
    xs = [x for x in xs if x is not None]
    return round(mean(xs), 1) if xs else None


def build(sweeps, settings, sweep_id: str) -> Dict[str, Any]:
    from .style import unpack
    manifest = sweeps.manifest(sweep_id)
    folder = sweeps.folder(sweep_id)
    cats = _categories(folder)
    cells = [c for c in manifest.get("cells") or [] if c.get("file") and not c.get("error")]
    con = sqlite3.connect(settings.catalog_path)
    con.row_factory = sqlite3.Row
    vis = {r["cell_file"]: (r["score"], json.loads(r["found"] or "[]"))
           for r in con.execute("select cell_file, score, found from vision_checks where sweep_id = ?", (sweep_id,))}
    stars = {r["cell_file"]: r["stars"] for r in con.execute(
        "select cell_file, stars from stacks where sweep_id = ? and stars is not null", (sweep_id,))}
    pairs = {}
    for r in con.execute("select cell_file, lora_name, ref_vec, lora_vec from sweep_style_pairs where sweep_id = ?",
                         (sweep_id,)):
        a, b = unpack(r["ref_vec"]), unpack(r["lora_vec"])
        na, nb = math.sqrt(sum(x * x for x in a)) or 1, math.sqrt(sum(x * x for x in b)) or 1
        pairs[r["cell_file"]] = (r["lora_name"], 1 - sum(x * y for x, y in zip(a, b)) / na / nb)
    con.close()

    rows = []
    for c in cells:
        ov = dict(c.get("overrides") or {})
        v = vis.get(c["file"], (None, []))
        rows.append({"file": c["file"], "ckpt": _ckpt(c, manifest), "block": block(ov), "ov": ov, "seed": c.get("seed"),
                     "prompt": ov.get("prompt") or "", "cat": cats.get(ov.get("prompt") or "", "(other)"),
                     "adh": v[0], "flags": [f for f in v[1] if f not in NOT_FLAWS], "stars": stars.get(c["file"]),
                     "sharp": (c.get("metrics") or {}).get("sharpness_tenengrad"), "time": c.get("time_s"),
                     "clip": (c.get("metrics") or {}).get("clip_fraction"),
                     "shift": pairs.get(c["file"], (None, None))[1]})
    ckpts = list(dict.fromkeys(r["ckpt"] for r in rows))
    base = next((k for k in ckpts if any(h in k.lower() for h in BASE_HINT)), None)
    by = defaultdict(list)
    for r in rows:
        by[r["ckpt"]].append(r)
    # reference values per (block A) prompt+seed on the base checkpoint, for deltas
    base_a = {(r["prompt"], r["seed"]): r["adh"] for r in by.get(base, []) if r["block"] == "A"}
    categories = sorted({r["cat"] for r in rows if r["block"] == "A"})
    out = []
    for k in ckpts:
        R = by[k]
        A = [r for r in R if r["block"] == "A"]
        cat = {}
        for cname in categories:
            xs = [r for r in A if r["cat"] == cname]
            cat[cname] = {"adh": _avg([r["adh"] for r in xs]), "stars": _avg([r["stars"] for r in xs]),
                          "vs_base": _avg([r["adh"] - base_a[(r["prompt"], r["seed"])] for r in xs
                                           if r["adh"] is not None and base_a.get((r["prompt"], r["seed"])) is not None])}
        flags = defaultdict(int)
        for r in R:
            for f in r["flags"]:
                flags[f] += 1
        # B1: recipes ranked by adherence (stars first when rated), sharpness as tie-break
        rec = defaultdict(list)
        for r in R:
            if r["block"] in ("A", "B1"):
                rec[recipe_name(r["ov"])].append(r)
        # every recipe (2026-11-30: all 25, not the top 5), compared on the B1 prompts only so they are like for like
        b1_prompts = {r["prompt"] for r in R if r["block"] == "B1"}
        def like(xs):
            same = [r for r in xs if r["prompt"] in b1_prompts and r["seed"] == 101]
            return same or xs
        recipes = sorted(({"recipe": n, "adh": _avg([r["adh"] for r in like(xs)]), "stars": _avg([r["stars"] for r in xs]),
                           "sharp": _avg([r["sharp"] for r in like(xs)]), "time": _avg([r["time"] for r in like(xs)]),
                           "clip": _avg([100 * r["clip"] for r in like(xs) if r["clip"] is not None]),
                           "n": len(like(xs))} for n, xs in rec.items()),
                         key=lambda x: (-(x["stars"] or 0), -(x["adh"] or 0), -(x["sharp"] or 0)))
        mus = defaultdict(list)
        for r in R:
            if r["block"] == "B2":
                mus[r["ov"].get("shift_mu_s1")].append(r["adh"])
        etas = defaultdict(list)
        for r in R:
            if r["block"] in ("B3",):
                etas[r["ov"].get("s1_eta")].append(r["adh"])
        ref_prompts = {r["prompt"] for r in R if r["block"] in ("B2", "B3", "B4")}
        ref_adh = _avg([r["adh"] for r in A if r["prompt"] in ref_prompts and r["seed"] == 101])
        cond = _avg([r["adh"] for r in R if r["block"] == "B4"])
        C = [r for r in R if r["block"] == "C"]
        c_ref = {r["prompt"]: r["adh"] for r in A if r["seed"] == 101}
        lora = {"adh": _avg([r["adh"] for r in C]),
                "vs_ref": _avg([r["adh"] - c_ref[r["prompt"]] for r in C if r["adh"] is not None and c_ref.get(r["prompt"]) is not None]),
                "shift": round(mean([r["shift"] for r in C if r["shift"] is not None]), 3) if any(r["shift"] is not None for r in C) else None,
                "stars": _avg([r["stars"] for r in C])}
        D = [r for r in R if r["block"] == "D"]
        dis = {}
        for r in D:
            w = re.search(r"@([\d.]+)", str(r["ov"].get("lora_stack"))).group(1)
            dis.setdefault(w, []).append(r["adh"])
        d_prompts = {r["prompt"] for r in D}
        distill = {"0": _avg([r["adh"] for r in A if r["prompt"] in d_prompts and r["seed"] == 101]),
                   **{w: _avg(v) for w, v in sorted(dis.items())}}
        out.append({
            "checkpoint": k, "is_base": k == base, "cells": len(R),
            "format": next((f for f in ("mxfp8", "nvfp4", "fp8", "int8", "bf16", "fp16") if f in k.lower()), ""),
            "sec": _avg([r["time"] for r in R]),
            "adh": _avg([r["adh"] for r in A]), "stars": _avg([r["stars"] for r in A]),
            "vs_base": _avg([cat[c]["vs_base"] for c in categories if cat[c]["vs_base"] is not None]),
            "categories": cat,
            "flaws": dict(sorted(flags.items(), key=lambda x: -x[1])), "flaw_rate": round(100 * sum(1 for r in R if r["flags"]) / len(R)),
            "recipes": recipes, "mu": {str(m): _avg(v) for m, v in sorted(mus.items(), key=lambda x: float(x[0]))},
            "eta": {"0.05 (ref)": ref_adh, **{str(e): _avg(v) for e, v in sorted(etas.items())}},
            "cond": {"off (ref)": ref_adh, "gentle": cond},
            "lora": lora, "distill": distill,
            "rated": sum(1 for r in R if r["stars"] is not None)})
    out.sort(key=lambda x: (-(x["stars"] or 0), -((x["vs_base"] or -999) if not x["is_base"] else 0)))
    return {"sweep": sweep_id, "base": base, "categories": categories, "checkpoints": out,
            "vision_cells": sum(1 for r in rows if r["adh"] is not None), "rated_cells": sum(1 for r in rows if r["stars"] is not None),
            "total_cells": len(rows)}


def annotate_cells(sweeps, sweep_id: str, cells: List[Dict[str, Any]]) -> None:
    """For the Sweeps page's compare view: each cell's test block and its 'same settings' group."""
    manifest = sweeps.manifest(sweep_id)
    by = {c.get("file"): c for c in manifest.get("cells") or []}
    for cell in cells:
        m = by.get(cell.get("file")) or {}
        ov = dict(m.get("overrides") or {})
        if not ov:
            continue
        cell["block"] = block(ov)
        cell["group"] = group_key(ov, m.get("seed"))