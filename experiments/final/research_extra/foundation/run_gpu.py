"""Run the fixed foundation classifiers on development-only folds."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import torch

from checkpoint_specs import MODELS

GRADES = np.arange(3, 9)
DEV_SHA = "bed2af973b65e866cd7edfa582df5203623f85c180c0489fcdf9284d4ea78444"



def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--package-path", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--development", type=Path, default=Path(__file__).resolve().parents[2]/"development/wines.csv")
    parser.add_argument("--development-sha", default=DEV_SHA)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.package_path:
        sys.path.insert(0, str(args.package_path.resolve()))
    spec = MODELS[args.model]
    checkpoint = (args.checkpoint_dir / spec["file"]).resolve()
    data = args.development
    assert sha(checkpoint) == spec["sha"] and sha(data) == args.development_sha
    assert torch.cuda.is_available()
    options = dict(n_estimators=8, device="cuda", random_state=42, model_path=str(checkpoint))
    if args.model == "tabicl":
        from tabicl import TabICLClassifier
        model_class = TabICLClassifier
        options["allow_auto_download"] = False
    else:
        from tabpfn import TabPFNClassifier
        model_class = TabPFNClassifier
    result_path = args.output / (args.model+"_extra")
    result_path.mkdir(parents=True, exist_ok=False)
    details = {
        "model": spec, "settings":dict(options, model_path=checkpoint.name), "seeds": args.seeds,
        "device": torch.cuda.get_device_name(), "torch": torch.__version__,
        "version": version(spec["package"]), "scikit_learn": version("scikit-learn"),
        "dependencies": {package: version(package) for package in ("numpy","scipy","pandas")},
        "code_sha": sha(Path(__file__)), "input_sha": args.development_sha,
        "preprocess": "unscaled numeric features passed to the package's default internal preprocessing",
    }
    (result_path/"run.json").write_text(json.dumps(details, indent=2))
    wines = pd.read_csv(data, float_precision="round_trip")
    features = wines.drop(columns=["wine_id", "quality"])
    grades = wines.quality
    timing = []
    for seed in args.seeds:
        for fold, (tr, va) in enumerate(KFold(5, shuffle=True, random_state=seed).split(features), 1):
            start = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            model = model_class(**options).fit(features.iloc[tr], grades.iloc[tr])
            prob = model.predict_proba(features.iloc[va])
            assert np.array_equal(model.classes_, GRADES)
            assert np.isfinite(prob).all() and np.allclose(prob.sum(1), 1, atol=1e-5)
            frame = pd.DataFrame(prob, columns=[f"p{k}" for k in GRADES])
            frame.insert(0, "wine_id", wines.wine_id.iloc[va].to_numpy())
            frame.insert(0, "fold", fold)
            frame.insert(0, "seed", seed)
            frame.to_csv(result_path/f"s{seed}_f{fold}.csv", index=False)
            torch.cuda.synchronize()
            timing.append({"seed": seed, "fold": fold, "seconds": time.perf_counter()-start,
                           "peak_bytes": torch.cuda.max_memory_allocated()})
            pd.DataFrame(timing).to_csv(result_path/"timings.csv", index=False)
            print(args.model, timing[-1], flush=True)
            del model


if __name__ == "__main__":
    main()
