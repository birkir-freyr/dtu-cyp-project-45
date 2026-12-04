import glob
import json
import subprocess
import pandas as pd

epochs = [10, 20, 25]
batch_size = [8, 16, 32]
weight_decay = [0.0001, 0.001, 0.01]

runs = []

for e in epochs:
    for bs in batch_size:
        for wd in weight_decay:
            subprocess.call(f"python finetune.py model=chemberta task=classification device=cpu train.epochs={e} train.batch_size={bs} train.weight_decay={wd}", shell=True)
            subprocess.call(f"python finetune.py model=chemberta task=regression device=cpu train.epochs={e} train.batch_size={bs} train.weight_decay={wd}", shell=True)

            classification_runs = glob.glob("runs/classification/chemberta/*")
            regression_runs = glob.glob("runs/regression/chemberta/*")
            
            newest_classification_run = sorted(classification_runs, reverse=True)[0]
            newest_regression_run = sorted(regression_runs, reverse=True)[0]
            
            with open(newest_classification_run + "/validation_metrics.json", "r") as f:
                classification_metrics = json.load(f)
            
            with open(newest_regression_run + "/validation_metrics.json", "r") as f:
                regression_metrics = json.load(f)
            
            regression_score = regression_metrics["macro_ST-RAE"]
            classification_score = classification_metrics["macro_MCC"]
            
            runs.append({
                "epochs": e,
                "batch_size": bs,
                "weight_decay": wd,
                "regression_score": regression_score,
                "classification_score": classification_score})
            
parameter_opti_data = pd.DataFrame(runs)
parameter_opti_data.to_csv("parameter_opti_chemberta.csv", index=False)

