"""Package only simulated numeric results and manifests. Exclude restricted checkpoints and images."""
import hashlib,sys,zipfile
from pathlib import Path

FILES=("audit.json source_hashes.json splits.csv original_grouped.csv eeye_epochs.csv historical.csv historical_runtime.csv historical_mlp_averages.csv "
       "epochs.csv fusion.csv predictions.csv grouped.csv pilot_split.csv pilot.csv pilot_epochs.csv grouped_fusion.csv grouped_fusion_splits.csv joint.csv joint_epochs.csv "
       "ten/pilot_split.csv ten/pilot.csv ten/pilot_epochs.csv ten/pilot_predictions.csv stress.csv subgroups.csv largest_errors.csv ensemble.csv "
       "benchmark.json paired.csv ridge_summary.csv frozen_random_encoder_summary.csv").split()

def run(out,path):
    with zipfile.ZipFile(path,"w",zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        sums=[]
        for relative in FILES:
            data=(out/relative).read_bytes()
            sums.append(hashlib.sha256(data).hexdigest()+"  "+relative)
            archive.writestr(relative,data)
        archive.writestr("SHA256SUMS.txt","\n".join(sums)+"\n")

if __name__=="__main__":run(Path(sys.argv[1]),Path(sys.argv[2]))
