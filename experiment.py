"""A paired, repeated nested-CV ledger for a modest regression improvement."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
import sklearn
from sklearn.datasets import load_diabetes
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from reporting import write_report

ROOT=Path(__file__).resolve().parent
SEEDS=(17,42,93)
ALPHAS=(.01,.1,1,10,100,1000)

def candidate(name,inner):
    if name=="Mean prediction":return DummyRegressor(strategy="mean")
    if name=="Linear regression":return make_pipeline(StandardScaler(),LinearRegression())
    steps=[PolynomialFeatures(2,include_bias=False)] if name=="Polynomial + Ridge" else []
    pipeline=make_pipeline(*steps,StandardScaler(),Ridge())
    return GridSearchCV(pipeline,{"ridge__alpha":ALPHAS},cv=inner,scoring="neg_root_mean_squared_error",n_jobs=1)

def run(seeds=SEEDS,folds=5):
    x,y=load_diabetes(return_X_y=True,as_frame=True,scaled=False)
    names=["Mean prediction","Linear regression","Ridge","Polynomial + Ridge"]
    ledger=[];repeats=[]
    for seed in seeds:
        predicted={name:np.empty(len(y)) for name in names}
        outer=KFold(folds,shuffle=True,random_state=seed)
        for fold,(train,test) in enumerate(outer.split(x),1):
            inner=KFold(3,shuffle=True,random_state=seed+fold)
            split_hash=hashlib.sha256(test.astype("int64").tobytes()).hexdigest()
            for name in names:
                model=candidate(name,inner)
                start=time.perf_counter();model.fit(x.iloc[train],y.iloc[train])
                p=model.predict(x.iloc[test]);predicted[name][test]=p
                ledger.append({"seed":seed,"fold":fold,"model":name,"training_rows":len(train),"test_rows":len(test),
                               "test_indices_sha256":split_hash,"rmse":float(root_mean_squared_error(y.iloc[test],p)),
                               "mae":float(mean_absolute_error(y.iloc[test],p)),
                               "fit_seconds":time.perf_counter()-start,
                               "alpha":model.best_params_["ridge__alpha"] if hasattr(model,"best_params_") else None})
        for name in names:
            repeats.append({"seed":seed,"model":name,"oof_rmse":float(root_mean_squared_error(y,predicted[name])),
                            "oof_mae":float(mean_absolute_error(y,predicted[name]))})
        print("Finished paired outer splits for seed",seed,flush=True)
    summary=[]
    for name in names:
        rows=[r for r in ledger if r["model"]==name]
        differences=[]
        for row in rows:
            baseline=next(r for r in ledger if r["seed"]==row["seed"] and r["fold"]==row["fold"] and r["model"]=="Linear regression")
            differences.append(baseline["rmse"]-row["rmse"])
        summary.append({"model":name,"mean_oof_rmse":float(np.mean([r["oof_rmse"] for r in repeats if r["model"]==name])),
                        "median_paired_rmse_gain":float(np.median(differences)),
                        "paired_gain_p10":float(np.quantile(differences,.1)),
                        "paired_gain_p90":float(np.quantile(differences,.9)),
                        "better_than_linear_folds":sum(d>0 for d in differences),"outer_folds":len(rows),
                        "fit_seconds":sum(r["fit_seconds"] for r in rows)})
    result={"protocol":"Predeclared repeated 5-fold outer evaluation; 3-fold inner alpha tuning.",
            "seeds":list(seeds),"alpha_grid":list(ALPHAS),"outer_folds_per_seed":folds,
            "data":{"name":"scikit-learn diabetes educational regression dataset","rows":len(y),"features":list(x.columns),
                    "sha256":hashlib.sha256(np.column_stack([x.to_numpy(),y]).astype("float64").tobytes()).hexdigest(),
                    "source":"https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html"},
            "runtime":{"python":platform.python_version(),"scikit_learn":sklearn.__version__,"numpy":np.__version__},
            "ledger":ledger,"repeats":repeats,"summary":summary,
            "historical_holdout":{"Linear regression":53.8534,"Ridge":53.7775,"Polynomial + Ridge":52.6663,"rows":89},
            "interpretation":"A positive paired gain means lower RMSE than linear regression on the same outer fold.",
            "limits":["Fold scores overlap in training data and repeats reuse the same 442 observations.",
                      "The 10th–90th percentile range is descriptive variation, not a confidence interval.",
                      "These results do not provide a new independent external test or clinical validation.",
                      "Training times are local measurements, not a hardware-independent performance benchmark."]}
    out=ROOT/"results";out.mkdir(exist_ok=True)
    (out/"experiment.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    render(result);return result

def render(result):
    body="""<div class="notice">The original 89-record holdout remains a historical result. This new experiment compares every model on the same outer splits and chooses alpha inside each training fold.</div>
    <section class="panel"><h2>Does the improvement keep showing up?</h2><div id="summary"></div><p class="muted">Positive gain is better than linear regression. The range describes fold variation; it is not a confidence interval.</p></section>
    <section class="panel"><h2>The experiment ledger</h2><div class="toolbar"><label>Repeat <select id="seed"><option value="">All seeds</option></select></label><label>Model <select id="model"><option value="">All models</option></select></label></div><div id="ledger"></div></section>
    <section class="panel"><h2>Each observation gets an outer prediction</h2><div id="repeats"></div><p>OOF RMSE pools all outer predictions within a repeat. It is different from an unweighted mean of fold RMSEs.</p></section>
    <section class="panel"><h2>Decisions I can explain</h2><p>The scaler learns inside each fit. Inner validation chooses alpha. Outer predictions measure the tuned procedure. A mean-prediction baseline checks whether the feature-based models add useful information.</p><div id="provenance"></div><ul id="limits"></ul></section>"""
    script="""
    const poly=D.summary.find(x=>x.model==='Polynomial + Ridge');
    cards([['Observations',D.data.rows,'Same educational dataset'],['Outer comparisons',D.ledger.length/4,'Paired across all models'],['Polynomial wins',poly.better_than_linear_folds+' / '+poly.outer_folds,'Lower RMSE than linear regression'],['Median paired gain',N(poly.median_paired_rmse_gain),'Target-score units']]);
    table('summary',['Model','Mean OOF RMSE','Median paired gain','10th–90th gain','Better folds','Fit seconds'],D.summary.map(r=>[r.model,N(r.mean_oof_rmse),N(r.median_paired_rmse_gain),N(r.paired_gain_p10)+' to '+N(r.paired_gain_p90),r.better_than_linear_folds+' / '+r.outer_folds,N(r.fit_seconds)]));
    document.getElementById('seed').innerHTML+=D.seeds.map(x=>'<option>'+x+'</option>').join('');
    document.getElementById('model').innerHTML+=D.summary.map(x=>'<option>'+E(x.model)+'</option>').join('');
    function ledger(){const s=document.getElementById('seed').value,m=document.getElementById('model').value;table('ledger',['Seed','Fold','Model','Train / test','Alpha','RMSE','MAE','Split hash'],D.ledger.filter(r=>(!s||r.seed===Number(s))&&(!m||r.model===m)).map(r=>[r.seed,r.fold,r.model,r.training_rows+' / '+r.test_rows,r.alpha??'Not tuned',N(r.rmse),N(r.mae),r.test_indices_sha256.slice(0,12)]));}
    document.getElementById('seed').addEventListener('change',ledger);document.getElementById('model').addEventListener('change',ledger);ledger();
    table('repeats',['Seed','Model','Pooled OOF RMSE','Pooled OOF MAE'],D.repeats.map(r=>[r.seed,r.model,N(r.oof_rmse),N(r.oof_mae)]));
    table('provenance',['Setting','Value'],[['Outer seeds',D.seeds.join(', ')],['Inner alpha grid',D.alpha_grid.join(', ')],['Dataset SHA-256',D.data.sha256],['Runtime',JSON.stringify(D.runtime)]]);
    document.getElementById('limits').innerHTML=D.limits.map(x=>'<li>'+E(x)+'</li>').join('');
    """
    write_report(ROOT/"experiment.html","Is a small improvement worth keeping?",
                 "Paired experiments make a modest regression gain easier to judge.",result,body,script)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.parse_args();run()
