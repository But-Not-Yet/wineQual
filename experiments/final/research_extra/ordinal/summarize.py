import pandas as pd
import numpy as np
from run import ARCHIVE, GRADES, HERE, ROOT

if ROOT == ARCHIVE:
    raise SystemExit("Set WINE_RUN to a reproduction directory.")

course = pd.read_csv(ROOT / 'development' / 'oof_predictions.csv')
nb = pd.read_csv(ROOT / 'research' / 'nb_oof.csv')
keys = ['seed', 'fold', 'wine_id', 'quality']
nb = nb.merge(course.query('seed == 42')[keys], on=['fold', 'wine_id'], validate='one_to_one')
assert len(nb) == len(course.query('seed == 42')) == 1087
proba = nb[[f'p{k}' for k in GRADES]].to_numpy()
median = GRADES[(proba.cumsum(1) >= 0.5).argmax(1)]
np.testing.assert_array_equal(median, nb['median'])
nb = nb.assign(model='gaussian_nb', raw=proba @ GRADES, integer=median)
comparators = [nb[keys + ['model', 'raw', 'integer']]]
for model in ['ridge', 'mlp_expanded']:
    comparators.append(course[keys].assign(model=model, raw=course[model],
                                          integer=np.rint(course[model]).astype(int)))
new = []
for group in ['ordinal', 'catboost']:
    frame = pd.read_csv(HERE / f'{group}_predictions.csv')
    for model, predictions in frame.groupby('model'):
        joined = predictions.merge(course[keys], on=keys, validate='one_to_one')
        assert len(joined) == len(predictions) == len(course) == 5435
        if group == 'ordinal':
            p = predictions[[f'p{k}' for k in GRADES]].to_numpy()
            np.testing.assert_allclose(p.sum(1), 1)
            np.testing.assert_allclose(p @ GRADES, predictions.raw)
            np.testing.assert_array_equal(GRADES[(p.cumsum(1) >= 0.5).argmax(1)], predictions.integer)
    new.append(frame)
results = pd.concat(new + comparators, ignore_index=True)
results['raw_abs'] = (results.raw - results.quality).abs()
results['int_abs'] = (results.integer - results.quality).abs()
results['correct'] = results.integer == results.quality
results['two_or_more'] = results.int_abs >= 2
assert results.integer.between(3, 8).all()
fold = results.groupby(['seed','fold','model']).agg(n=('wine_id','size'), raw_mae=('raw_abs','mean'),
                                            integer_mae=('int_abs','mean'), accuracy=('correct','mean'))
fold.to_csv(HERE / 'fold_metrics.csv')
seed = fold.groupby(['seed','model']).mean()
seed.to_csv(HERE / 'seed_metrics.csv')
seed.groupby('model').agg(seeds=('raw_mae','size'),raw_mae=('raw_mae','mean'),
                          integer_mae=('integer_mae','mean'),accuracy=('accuracy','mean')).to_csv(HERE / 'overall_metrics.csv')
grade = results.query('seed == 42').groupby(['model','quality']).agg(
    n=('wine_id','size'), exact=('correct','sum'), int_abs_sum=('int_abs','sum'),
    integer_mae=('int_abs','mean'), miss_by_two_or_more=('two_or_more','sum'))
grade.to_csv(HERE / 'grade_metrics_seed42.csv')
counts = results.query('seed == 42').groupby(['model','quality','integer']).size().rename('n')
counts.to_csv(HERE / 'confusion_seed42.csv')
print(seed.round(5).to_string())
