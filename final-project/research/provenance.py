"""Archive aggregate performance rows and fingerprints of restricted, local sources."""
import hashlib,json,sys
from pathlib import Path
import pandas as pd

def run(root,out):
    perf=pd.read_csv(root/"results1/summary_all_models.csv")
    names={"CNN only | EfficientNetB0":"CNN","MLP only | F5 | MLP-Deep":"MLP F5","MLP only | F7 | MLP-Wide":"MLP F7",
           "CNN + MLP | F5 | SimpleCNN":"Fusion F5","CNN + MLP | F7 | SimpleCNN":"Fusion F7"}
    perf["label"]=perf.model.map(names);assert perf.label.notna().all()
    perf.to_csv(out/"historical_runtime.csv",index=False)
    compare=pd.read_csv(root/"results1/mlp_model_comparison.csv")
    compare[compare.best.notna()].to_csv(out/"historical_mlp_averages.csv",index=False)
    files=[root/"generate_data.py",root/"E-Eye_Part3_CNN_MLP.ipynb",root/"E-Eye_CNN-MLP-CNNMLP.ipynb",
           *[root/f"results1/{family}_test_predictions.csv" for family in ("cnn","mlp","fusion")]]
    (out/"source_hashes.json").write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))

if __name__=="__main__":run(Path(sys.argv[1]),Path(sys.argv[2]))
