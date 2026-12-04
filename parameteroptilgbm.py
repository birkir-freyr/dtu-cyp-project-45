import glob
import json
import subprocess
import pandas as pd

learning_rate = [0.01, 0.02, 0.03, 0.04, 0.05]
num_leaves = [10, 20, 31, 40, 50]
n_estimators = [2000, 3000, 4000, 5000, 6000]
reg_lambda = [0.1, 0.5, 1.0, 1.5, 2.0]

runs = []

for lr in learning_rate:
    for nl in num_leaves:
        for ne in n_estimators:
            for rl in reg_lambda:
                subprocess.call(f"python finetune.py model=morgan_rdkit_lgbm task=classification model.params.learning_rate={lr} model.params.num_leaves={nl} model.params.n_estimators={ne} model.params.reg_lambda={rl}", shell=True)
                subprocess.call(f"python finetune.py model=morgan_rdkit_lgbm task=regression model.params.learning_rate={lr} model.params.num_leaves={nl} model.params.n_estimators={ne} model.params.reg_lambda={rl}", shell=True)
                
                
                classification_runs = glob.glob("runs/classification/morgan_rdkit_lgbm/*")
                regression_runs = glob.glob("runs/regression/morgan_rdkit_lgbm/*")
                
                newest_classification_run = sorted(classification_runs, reverse=True)[0]
                newest_regression_run = sorted(regression_runs, reverse=True)[0]
                
                with open(newest_classification_run + "/validation_metrics.json", "r") as f:
                    classification_metrics = json.load(f)
                
                with open(newest_regression_run + "/validation_metrics.json", "r") as f:
                    regression_metrics = json.load(f)
                
                regression_score = regression_metrics["macro_ST-RAE"]
                classification_score = classification_metrics["macro_MCC"]
                
                runs.append({
                    "learning_rate": lr,
                    "num_leaves": nl,
                    "n_estimators": ne,
                    "reg_lamda": rl,
                    "regression_score": regression_score,
                    "classification_score": classification_score})
                
parameter_opti_data = pd.DataFrame(runs)
parameter_opti_data.to_csv("parameter_opti_lgbm.csv", index=False)