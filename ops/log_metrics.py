"""Log reproducible metrics to a local MLflow database without publishing anything."""
import os
import json
from pathlib import Path
os.environ["MLFLOW_DISABLE_TELEMETRY"]="true"
import mlflow

def run():
    root=Path(__file__).resolve().parents[1]
    folder=root/'frontend/src/results'
    mlflow.set_tracking_uri('sqlite:///'+(root/'evaluation/mlflow.db').as_posix())
    mlflow.set_experiment('SeaGuard-local')
    for filename in ('motion','anomaly','collision','collision1','explain','horizons'):
        payload=json.loads((folder/(filename+'.json')).read_text())
        with mlflow.start_run(run_name=filename):
            mlflow.log_artifact(str(folder/(filename+'.json')))
            if filename=='motion':
                for r in payload['metrics']:
                    mlflow.log_metrics({r['model']+'_'+k:v for k,v in r.items() if k!='model'})
                mlflow.log_params({'seed':73,'test_ships':payload['ships'][1],'horizon_s':180})
            elif filename=='horizons':
                for m,r in payload.items():
                    for method in ['constant','ml']:
                        mlflow.log_metric(method+'_'+m,r[method][0])
            elif filename=='explain':
                mlflow.log_metrics({k:v for k,v in payload.items() if k!='features'})
            else:
                for name,values in payload.items():
                    if isinstance(values,dict):
                        mlflow.log_metrics({name+'_'+k:v for k,v in values.items() if isinstance(v,(int,float))})
    print('Logged six reports to evaluation/mlflow.db')

if __name__=='__main__':
    run()
