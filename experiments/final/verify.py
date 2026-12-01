"""Verify archived wine-quality scores without refitting or replacing predictions."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/"code"),str(ROOT/"research_extra")]
from develop import REPO, digest, raw_frame
from evaluate import read, summarize
from verify_development import main as verify_development

COURSE = ROOT/"course"
RESEARCH = ROOT/"research"
TABPFN = ROOT/"research_extra/tabpfn_holdout"
GRADES = np.arange(3,9)
DRAWS = 10_000
BOOT_SEED = 54201


def json_file(path):
    return json.loads(path.read_text())


def same_table(actual, expected):
    pd.testing.assert_frame_equal(actual,expected,check_dtype=False,rtol=0,atol=2e-12)


def paired_interval(d):
    i = np.random.default_rng(BOOT_SEED).integers(len(d),size=(DRAWS,len(d)))
    return np.quantile(d[i].mean(1), [.025,.975])


def verify_primary():
    saved = json_file(COURSE/"score_receipt.json")
    for file, key in (("test_scored.csv","scored_sha256"),("test_predictions_blind.csv","blind_sha256")):
        assert digest(COURSE/file)==saved[key]
    scores = read(COURSE/"test_scored.csv")
    same_table(scores.drop(columns="quality"), read(COURSE/"test_predictions_blind.csv"))
    ids = read(ROOT/"frozen/holdout_ids.csv").wine_id.to_numpy()
    wines = raw_frame(REPO/"data/winequality-red.csv")
    dev, test = train_test_split(np.arange(len(wines)), test_size=.20, random_state=42)
    context = read(ROOT/"development/wines.csv")
    np.testing.assert_array_equal(context.wine_id,dev)
    np.testing.assert_array_equal(ids,test)
    np.testing.assert_array_equal(scores.wine_id,ids)
    np.testing.assert_array_equal(scores.quality,wines.iloc[ids].quality)
    same_table(context.drop(columns="wine_id"), wines.iloc[dev].reset_index(drop=True))
    ties = read(COURSE/"tie_diagnostics.csv")
    y = scores.quality.to_numpy()
    loss = abs(scores.mlp_expanded-y).to_numpy()
    for row in ties.itertuples(index=False):
        d = loss-abs(scores[row.reference].to_numpy()-y)
        se = d.std(ddof=1)/np.sqrt(len(d))
        actual = [len(d),(d<0).sum(),(d>0).sum(),(d==0).sum(),d.mean(),d.std(ddof=1),se,d.mean()/se]
        np.testing.assert_allclose(actual, list(row)[1:],rtol=0,atol=1e-12)
    with TemporaryDirectory() as tmp:
        summarize(output=Path(tmp), archived=True)
        for name in ("results.csv","contrasts.csv","rounded_counts.csv"):
            same_table(read(Path(tmp)/name),read(COURSE/name))
    return scores


def gocs_scores(course):
    blind_path = RESEARCH/"gocs_test_blind.csv"
    receipt = json_file(RESEARCH/"gocs_prediction_receipt.json")
    assert digest(blind_path)==receipt["blind_sha256"]
    assert digest(RESEARCH/"gocs_lock.json")==receipt["design_sha256"]
    blind = read(blind_path)
    scored = read(RESEARCH/"gocs_test_scored.csv")
    np.testing.assert_array_equal(blind.wine_id,course.wine_id)
    np.testing.assert_array_equal(scored.quality,course.quality)
    same_table(blind,scored[blind.columns])
    p = blind[[f"p{k}" for k in GRADES]].to_numpy()
    np.testing.assert_allclose(p.sum(1),1,atol=1e-12)
    np.testing.assert_array_equal(blind.gocs,GRADES[p.argmax(1)])
    np.testing.assert_array_equal(scored.mlp_rounded,np.rint(course.mlp_expanded))
    saved = json_file(RESEARCH/"gocs_test_results.json")
    y = course.quality.to_numpy()
    losses = {name:abs(scored[name].to_numpy()-y) for name in ("gocs","mlp_rounded")}
    for name,d in losses.items():
        np.testing.assert_allclose([d.mean(), (d==0).mean(),np.mean([d[y==k].mean() for k in GRADES])],
                                   [saved[name][k] for k in ("integer_mae","accuracy","amae")],atol=1e-13)
    d = losses["gocs"]-losses["mlp_rounded"]
    got = saved["posthoc_gocs_minus_rounded_mlp"]
    np.testing.assert_allclose([d.mean(),*paired_interval(d)],[got["delta"],*got["ci"]],atol=1e-13)
    return blind.gocs.to_numpy()


def score_tabpfn(path, course, gocs, comparisons=None):
    blind = read(path)
    y = course.quality.to_numpy()
    np.testing.assert_array_equal(blind.wine_id,course.wine_id)
    assert set(blind)=={"wine_id","posterior_mean","posterior_median",*[f"p{k}" for k in GRADES]}
    p = blind[[f"p{k}" for k in GRADES]].to_numpy()
    assert np.isfinite(p).all() and (p>=0).all()
    np.testing.assert_allclose(p.sum(1),1,atol=1e-6,rtol=0)
    np.testing.assert_allclose(blind.posterior_mean,p@GRADES,atol=5e-6,rtol=0)
    np.testing.assert_array_equal(blind.posterior_median, GRADES[(p.cumsum(1)<.5).sum(1)])
    data = pd.DataFrame(dict(wine_id=blind.wine_id,quality=y,tabpfn_mean=blind.posterior_mean,
                             tabpfn_median=blind.posterior_median,mlp_expanded=course.mlp_expanded,
                             mlp_rounded=np.rint(course.mlp_expanded).astype(int),gocs=gocs))
    loss = {k:abs(data[k].to_numpy()-y) for k in ("tabpfn_mean","mlp_expanded","tabpfn_median","mlp_rounded","gocs")}
    totals = [dict(model=k,n=len(d),absolute_error_sum=d.sum(),mae=d.mean(),
                   accuracy=(d==0).mean() if k not in {"tabpfn_mean","mlp_expanded"} else np.nan)
              for k,d in loss.items()]
    contrasts = []
    if comparisons is None:
        comparisons = json_file(TABPFN/"scoring_lock.json")["comparisons"]
    for first, second in comparisons:
        d = loss[first]-loss[second]
        data[f"delta_{first}_minus_{second}"] = d
        lo,hi = paired_interval(d)
        contrasts.append(dict(first=first,second=second,n=len(d),difference=d.mean(),ci_low=lo,ci_high=hi,
                               lower_wines=(d<0).sum(),higher_wines=(d>0).sum(),equal_wines=(d==0).sum()))
    return {name:frame for name,frame in zip(("wine_scores","metrics","contrasts"),
                                         (data,pd.DataFrame(totals),pd.DataFrame(contrasts)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-tabpfn", type=Path,
                        help="Optional reproduced blind CSV to score and print; archived files stay unchanged.")
    args = parser.parse_args()
    course = verify_primary()
    gocs = gocs_scores(course)
    producer = json_file(TABPFN/"blind_receipt.json")
    scorer = json_file(TABPFN/"scoring_receipt.json")
    saved = TABPFN/"blind_predictions.csv"
    assert digest(saved)==producer["predictions_sha256"]
    assert digest(TABPFN/"design.json")==producer["design_sha256"]
    assert digest(TABPFN/"blind_receipt.json")==scorer["producer_receipt_sha256"]
    assert digest(TABPFN/"scoring_lock.json")==scorer["scorer_lock_sha256"]
    assert digest(TABPFN/"score_tabpfn.py")==json_file(TABPFN/"scoring_lock.json")["scorer_sha256"]
    for path in (saved,ROOT/"frozen/holdout_ids.csv",COURSE/"test_scored.csv",RESEARCH/"gocs_test_blind.csv",
                 RESEARCH/"gocs_test_scored.csv"):
        assert digest(path)==scorer["scored_inputs"][path.name]
    for suffix, recomputed in score_tabpfn(saved,course,gocs).items():
        archive = TABPFN/f"tabpfn_independent_{suffix}.csv"
        assert digest(archive)==scorer["output_sha256"][archive.name]
        same_table(recomputed, read(archive))
    result = verify_development()
    print(f"Verified main and exploratory holdout scores on {len(course)} wines, including paired intervals.")
    print(f"Verified {result['models']} development models and {result['model_wine_rows_aligned']:,} "
          f"fold-level wine predictions on {result['reference_folds']} reference folds.")
    if args.replay_tabpfn:
        replay = score_tabpfn(args.replay_tabpfn,course,gocs)
        for kind in ("metrics","contrasts"):
            print(replay[kind].to_string(index=False))


if __name__ == "__main__":
    main()
