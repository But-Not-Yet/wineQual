"""Recreate frozen deduplicated IDs and export only predictors of test rows."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

source_dir = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("output",type=Path)
parser.add_argument("--run-dir",type=Path,default=source_dir.parents[1])
args = parser.parse_args()
here = args.output.resolve()
run = args.run_dir.resolve()
raw = source_dir.parents[3]/"data/winequality-red.csv"
dev = run/"development/wines.csv"
ids = run/"frozen/holdout_ids.csv"

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

assert digest(raw) == "4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e"
if (here/"design.json").exists():
    raise FileExistsError(here/"design.json")
here.mkdir(parents=True,exist_ok=True)
source = pd.read_csv(raw, sep=None, engine="python")
assert source.shape == (1599,12)
# The original index was formed after dropping exact full-row duplicates.
features = source.drop_duplicates().reset_index(drop=True).drop(columns="quality")
del source
assert len(features)==1359
test_ids = pd.read_csv(ids).wine_id
train_ids = pd.read_csv(dev,usecols=["wine_id"]).wine_id
assert test_ids.is_unique and train_ids.is_unique
assert set(train_ids).isdisjoint(test_ids)
assert (len(train_ids),len(test_ids))==(1087,272)
export = features.iloc[test_ids].copy()
export.insert(0,"wine_id",test_ids.to_numpy())
test_file=here/"test_features.csv"
export.to_csv(test_file,index=False)
receipt = {
    "frozen_utc":datetime.now(timezone.utc).isoformat(),
    "stage":"Reproduction of the previously scored exploratory evaluation",
    "hashes":{"raw_source":digest(raw),"development":digest(dev),"holdout_ids":digest(ids),
              "test_features":digest(test_file),"feature_code":digest(Path(__file__)),
              "inference_code":digest(source_dir/"predict.py"),
              "checkpoint":"f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f"},
    "model":{"package":"tabpfn 10.3.0","weight_source":"https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/275f19d2add9c2c0de38f9ebaded3856599fa2e7/tabpfn-v2-classifier.ckpt",
             "settings":{"n_estimators":8,"random_state":42,"device":"cuda"},
             "training":"Fit on fixed 1,087 development samples and 11 unscaled numeric columns, built-in preprocessing, no tuning"},
    "scoring":{
        "primary_exploratory":"Continuous MAE of TabPFN posterior mean vs course expanded MLP raw output",
        "secondary":["Integer MAE of TabPFN lower posterior median vs rounded expanded MLP",
                     "Integer MAE of TabPFN lower posterior median vs original GOCS soft vote mode"],
        "paired_difference_sign":"TabPFN minus comparator",
        "paired_interval":"Per-wine paired percentile bootstrap, 10,000 replicates, random seed 54201, exploratory pointwise intervals"},
    "pretraining_provenance":"Published method uses synthetic pretraining. The official model file and revision alone do not establish whether this dataset figured in historical benchmark or checkpoint selection. No known use of the course holdout split."}
(here/"design.json").write_text(json.dumps(receipt,indent=2)+"\n")
