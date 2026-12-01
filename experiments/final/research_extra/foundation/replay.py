"""Replay the foundation-model suite using only a fresh training and scoring tree."""
import argparse
import hashlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1]
HOLDOUT_CODE = HERE.parent / "tabpfn_holdout"
MODELS = ("tabicl", "tabpfn")
SEEDS = range(42, 47)
COMPARISONS = [["tabpfn_mean", "mlp_expanded"],
               ["tabpfn_median", "mlp_rounded"],
               ["tabpfn_median", "gocs"]]


def read_json(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_python(executable, script, *args, gpu=False):
    env = {**os.environ, "HF_HUB_OFFLINE": "1"} if gpu else os.environ
    subprocess.run([executable, str(script), *map(str, args)], check=True, env=env)


def prepare(tree, cpu, holdout):
    run_python(cpu, HOLDOUT_CODE/"prepare_features.py", holdout, "--run-dir", tree)
    # Lock the decision rules before the GPU inference and the score join.
    path = holdout/"design.json"
    design = read_json(path)
    design["scoring"]["comparisons"] = COMPARISONS
    design["hashes"]["replay_code"] = sha(Path(__file__))
    path.write_text(json.dumps(design, indent=2)+"\n")


def predict(tree, gpu, options, foundation, holdout):
    checkpoint_dir, tabicl_packages, tabpfn_packages = options
    # Each model may have a separate target directory for Python packages.
    def package_flag(path):
        return ["--package-path", path] if path else []

    design = read_json(holdout/"design.json")
    dev = tree/"development/wines.csv"
    expected = design["hashes"]["development"]
    assert expected == sha(dev)
    for model, path in zip(MODELS, (tabicl_packages, tabpfn_packages)):
        run_python(gpu,HERE/"run_gpu.py",model,"--seeds",*SEEDS,
                   "--development",dev,"--development-sha",expected,
                   "--checkpoint-dir",checkpoint_dir,"--output",foundation,
                   *package_flag(path),gpu=True)
    run_python(gpu,HOLDOUT_CODE/"predict.py",holdout,checkpoint_dir/"tabpfn-v2-classifier.ckpt",
               "--development",dev,*package_flag(tabpfn_packages),gpu=True)


def score(tree, foundation, holdout):
    import numpy as np
    import pandas as pd
    from summarize import evaluate

    sys.path.insert(0, str(ARCHIVE))
    from verify import score_tabpfn

    if (holdout/"scoring_receipt.json").exists():
        raise FileExistsError("This reproduction already has a scoring receipt.")
    # Read only the newly generated fold files. Exact keys are verified per fold.
    wines = pd.read_csv(tree/"development/wines.csv")
    development_sha = sha(tree/"development/wines.csv")
    metrics, calibration = [], []
    for model in MODELS:
        out = foundation/(model+"_extra")
        logs = read_json(out/"run.json")
        assert logs["input_sha"] == development_sha and logs["seeds"] == list(SEEDS)
        assert logs["code_sha"] == sha(HERE/"run_gpu.py")
        paths = {out/f"s{seed}_f{fold}.csv" for seed in SEEDS for fold in range(1,6)}
        assert paths == set(out.glob("s*_f*.csv"))
        probabilities = pd.concat([pd.read_csv(p) for p in sorted(paths)], ignore_index=True)
        assert len(probabilities)==5435 and not probabilities.duplicated(["seed","wine_id"]).any()
        assert sorted(probabilities.seed.unique())==list(SEEDS)
        points, bins = evaluate(model, probabilities, wines)
        metrics.extend(points)
        calibration.extend(bins)
    folds = pd.DataFrame(metrics)
    folds.to_csv(foundation/"fold_metrics.csv",index=False)
    seed_metrics = folds.drop(columns=["fold","n"]).groupby(["model","seed"]).mean()
    seed_metrics.to_csv(foundation/"seed_metrics.csv")
    seed_metrics.groupby("model").mean().to_csv(foundation/"overall_metrics.csv")
    pd.DataFrame(calibration).to_csv(foundation/"calibration.csv",index=False)

    design_path = holdout/"design.json"
    design = read_json(design_path)
    blind = holdout/"blind_predictions.csv"
    producer_path = holdout/"blind_receipt.json"
    producer = read_json(producer_path)
    assert producer["design_sha256"] == sha(design_path)
    assert producer["predictions_sha256"] == sha(blind)
    assert design["hashes"]["development"] == development_sha
    ids_path = tree/"frozen/holdout_ids.csv"
    assert design["hashes"]["holdout_ids"] == sha(ids_path)
    ids = pd.read_csv(ids_path).wine_id
    course_path = tree/"course/test_scored.csv"
    gocs_path = tree/"research/gocs_test_scored.csv"
    gocs_blind = tree/"research/gocs_test_blind.csv"
    course = pd.read_csv(course_path, float_precision="round_trip")
    gocs = pd.read_csv(gocs_path, float_precision="round_trip")
    raw_gocs = pd.read_csv(gocs_blind, float_precision="round_trip")
    assert len(ids)==272 and ids.is_unique and set(ids).isdisjoint(wines.wine_id)
    assert all(x.wine_id.equals(ids) for x in (course, gocs, raw_gocs))
    np.testing.assert_array_equal(course.quality,gocs.quality)
    np.testing.assert_array_equal(gocs.gocs,raw_gocs.gocs)
    assert read_json(tree/"course/score_receipt.json")["scored_sha256"] == sha(course_path)
    assert read_json(tree/"research/gocs_prediction_receipt.json")["blind_sha256"] == sha(gocs_blind)
    outputs = {}
    tables = score_tabpfn(blind,course,gocs.gocs.to_numpy(),design["scoring"]["comparisons"])
    for name, frame in tables.items():
        path = holdout/f"tabpfn_independent_{name}.csv"
        frame.to_csv(path,index=False)
        outputs[path.name] = sha(path)
    receipt = {
        "stage": "reproduction", "scored_utc": datetime.now(timezone.utc).isoformat(),
        "replay_code_sha256": sha(Path(__file__)), "producer_receipt_sha256": sha(producer_path),
        "n": len(ids), "scored_inputs": {p.name: sha(p) for p in (blind, course_path, gocs_path, ids_path)},
        "output_sha256": outputs,
    }
    (holdout/"scoring_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(tables["metrics"].to_string(index=False), flush=True)
    print(tables["contrasts"].to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--phase",choices=("all","prepare","gpu","score"),default="all")
    parser.add_argument("--cpu-python",default=sys.executable)
    parser.add_argument("--gpu-python",default=sys.executable)
    parser.add_argument("--checkpoint-dir",type=Path)
    parser.add_argument("--gpu-package-path",type=Path,
                        help="Optional shared directory of GPU dependencies installed with pip --target.")
    for model in MODELS:
        parser.add_argument(f"--{model}-package-path",type=Path,
                            help=f"Optional separate --target package directory for {model}.")
    args = parser.parse_args()
    tree = args.run_dir.resolve()
    if tree == ARCHIVE or ARCHIVE in tree.parents:
        parser.error("Use a fresh run directory outside the archived evidence tree.")
    foundation = tree/"research_extra/foundation"
    holdout = tree/"research_extra/tabpfn_holdout"
    if args.phase in {"all","gpu"} and not args.checkpoint_dir:
        parser.error("--checkpoint-dir is required for GPU inference.")
    if args.phase in {"all","prepare"}:
        prepare(tree,args.cpu_python,holdout)
    if args.phase in {"all","gpu"}:
        options = (args.checkpoint_dir,
                   args.tabicl_package_path or args.gpu_package_path,
                   args.tabpfn_package_path or args.gpu_package_path)
        predict(tree,args.gpu_python,options,foundation,holdout)
    if args.phase in {"all","score"}:
        if args.cpu_python != sys.executable:
            run_python(args.cpu_python,Path(__file__), "--run-dir",tree,"--phase","score")
        else:
            score(tree, foundation, holdout)


if __name__ == "__main__":
    main()
