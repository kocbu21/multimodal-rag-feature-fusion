"""Turn the cross-validated picks of experiments_v2.py into a config for the live search path.

The live system uses one setting, the mean of the two folds' picks (nothing is tuned on the evaluated queries
beyond what CV already chose). Writes configs/v2_<dataset>_<encoder>.yaml for each encoder.

python scripts/v2_live_config.py --dataset flickr1k
"""

import argparse
import json
import re

import _bootstrap
import numpy as np
import yaml

from mmrag.config import resolve


def image_route(i2t: dict | None, enc_short: str) -> dict:
    """Live settings for image-only queries from the image -> text run (v4 routing): query-side fusion of the query
    image with its own caption, the caption's BGE channel against text documents, and ITM reranking of text hits.
    Region and ITC channels are not indexed for text documents in the live store, so only these two are used."""
    if not i2t or enc_short not in i2t.get("picked", {}):
        return {}
    folds = i2t["picked"][enc_short]
    w = float(np.mean([f["w"] for f in folds]))
    route = {"query_captioner": "Salesforce/blip-image-captioning-large",
             "query_alpha": round(float(np.mean([f["alpha"] for f in folds])), 3),
             "weights": {"text": round(1 - w, 3), "te_text": round(w, 3)},
             "adaptive_tau": round(float(np.mean([f.get("tau", 0.0) for f in folds])), 3)}
    rr = i2t.get("rerank_picks", {}).get(f"{enc_short} final -> rerank ITM")
    if rr:
        route["rerank_k"] = int(max(p[0] for p in rr))
        route["rerank_weight"] = round(float(np.mean([p[1] if not isinstance(p[1], list) else p[1][0] for p in rr])), 3)
    return route


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="flickr1k")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    res = json.loads(resolve(f"results/json/{args.dataset}_v2{args.tag}.json").read_text(encoding="utf-8"))
    p_i2t = resolve(f"results/json/{args.dataset}_v2{args.tag}_i2t.json")
    i2t = json.loads(p_i2t.read_text(encoding="utf-8")) if p_i2t.exists() else None
    for enc_short, folds in res["picked"].items():
        flat = res["live_flat_weights_suggestion"][enc_short]
        weights = {k: round(float(np.mean([f[k] for f in flat])), 3) for k in flat[0]}
        hub = [f.get("hub", [20.0, 0.0]) for f in folds]
        rr_key = f"{enc_short} final -> rerank ITM+ITC"
        rr = res["rerank_picks"].get(rr_key) or res["rerank_picks"].get(f"{enc_short} final -> rerank ITM")
        reranker = {}
        if rr:
            K = int(max(p[0] for p in rr))
            lam = [p[1] if isinstance(p[1], list) else [p[1], 0.0] for p in rr]
            reranker = {"top_k": K, "weight": round(float(np.mean([l[0] for l in lam])), 3),
                        "itc_weight": round(float(np.mean([l[1] for l in lam])), 3)}
        cfg = {"fusion": {"alpha": float(np.mean([f["alpha"] for f in folds])), "full_weights": weights,
                          "hub_beta": float(np.mean([h[0] for h in hub])), "hub_rho": float(np.mean([h[1] for h in hub]))},
               "reranker": reranker}
        if any("tau" in f for f in folds):
            cfg["fusion"]["adaptive_tau"] = round(float(np.mean([f.get("tau", 0.0) for f in folds])), 3)
        route = image_route(i2t, enc_short)
        if route:
            cfg["fusion"]["routes"] = {"image": route}
        full = res.get("encoder_short", {}).get(enc_short, enc_short)
        enc_slug = re.sub(r"[^a-zA-Z0-9]+", "-", full.split("/")[-1])
        out = resolve(f"configs/v2_{args.dataset}_{enc_slug}{args.tag}.yaml")
        out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        print(f"{out}:\n{yaml.safe_dump(cfg, sort_keys=False)}")
        v3 = res.get("v3") or {}
        if v3.get("zero_shot"):
            ps, models = v3["zero_shot"], v3["models"]
            cfg3 = {"fusion": cfg["fusion"], "reranker": {
                "top_k": int(max(p["K"] for p in ps)),
                "weight": round(float(np.mean([p["lam"][0] for p in ps])), 3),
                "itc_weight": round(float(np.mean([p["lam"][1] for p in ps])), 3),
                "extra": [{"name": m, "weight": round(float(np.mean([p.get(f"x{j}", 0.0) for p in ps])), 3)}
                          for j, m in enumerate(models["extra"])],
                "vlm": {"name": models["vlm"], "top_m": int(max(p.get("M", 0) for p in ps)),
                        "weight": round(float(np.mean([p.get("gv", 0.0) for p in ps])), 3)} if models["vlm"] else {}}}
            ver = "v4" if res.get("adaptive") else "v3"
            out3 = resolve(f"configs/{ver}_{args.dataset}_{enc_slug}.yaml")
            out3.write_text(yaml.safe_dump(cfg3, sort_keys=False), encoding="utf-8")
            print(f"{out3}:\n{yaml.safe_dump(cfg3, sort_keys=False)}")


if __name__ == "__main__":
    main()
