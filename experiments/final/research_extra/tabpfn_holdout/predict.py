"""Fit the fixed TabPFN-2 configuration and save blind test predictions."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import torch


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


parser = argparse.ArgumentParser()
parser.add_argument("output",type=Path,help="Design and feature directory from prepare_features.py")
parser.add_argument("checkpoint",type=Path)
parser.add_argument("--development", type=Path, default=Path(__file__).resolve().parents[2]/"development/wines.csv")
parser.add_argument("--package-path",type=Path)
args = parser.parse_args()
here = args.output
config = json.loads((here/"design.json").read_text())
context = args.development
test_x = here/"test_features.csv"
assert digest(context) == config["hashes"]["development"]
assert digest(test_x) == config["hashes"]["test_features"]
assert digest(Path(__file__)) == config["hashes"]["inference_code"]
if args.package_path:
    sys.path.insert(0,str(args.package_path.resolve()))
from tabpfn import TabPFNClassifier

checkpoint = args.checkpoint.resolve()
assert digest(checkpoint) == config["hashes"]["checkpoint"]
assert version("tabpfn") == "10.3.0" and torch.cuda.is_available()
out = here/"blind_predictions.csv"
if out.exists():
    raise FileExistsError(out)
wines = pd.read_csv(context, float_precision="round_trip")
design = pd.read_csv(test_x, float_precision="round_trip")
train_x = wines.drop(columns=["wine_id","quality"])
assert tuple(design.columns) == ("wine_id",*train_x.columns)
assert len(wines) == 1087 and len(design) == 272
assert design.wine_id.is_unique and wines.wine_id.is_unique
assert set(wines.wine_id).isdisjoint(design.wine_id)
grades = np.arange(3,9)
torch.set_num_threads(2)
settings = config["model"]["settings"]
classifier = TabPFNClassifier(model_path=checkpoint, **settings)
classifier.fit(train_x,wines.quality)
assert np.array_equal(classifier.classes_,grades)
p = classifier.predict_proba(design.drop(columns="wine_id")).astype(np.float64)
assert p.shape == (272,6) and np.isfinite(p).all() and (p>=0).all()
np.testing.assert_allclose(p.sum(axis=1),1,rtol=0,atol=1e-6)
p /= p.sum(axis=1,keepdims=True)
frame = pd.DataFrame(p,columns=[f"p{i}" for i in grades])
frame.insert(0,"wine_id",design.wine_id)
frame["posterior_mean"] = p @ grades
frame["posterior_median"] = grades[(p.cumsum(axis=1)<.5).sum(axis=1)]
frame.to_csv(out,index=False)
receipt = {"completed_utc":datetime.now(timezone.utc).isoformat(),
           "predictions_sha256":digest(out),"design_sha256":digest(here/"design.json"),
           "software":{"python":platform.python_version(),"torch":torch.__version__,**{
               pkg:version(pkg) for pkg in ["tabpfn","numpy","pandas","scikit-learn","scipy","skrub","lightgbm"]}},
           "device":torch.cuda.get_device_name(),"rows":len(frame)}
(here/"blind_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
