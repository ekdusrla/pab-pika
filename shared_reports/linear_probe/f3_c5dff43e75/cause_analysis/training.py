"""Score saved training features with the frozen final Ridge weights on CPU."""
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from aggregate import ROOT, digest, sha, verify

def main():
    doc = verify(ROOT/"manifest.json")
    model = verify(ROOT/"fit/model.json")
    artifact = ROOT/"fit"/model["weights"]
    assert sha(artifact)==model["weights_sha256"]
    with np.load(artifact,allow_pickle=False) as z:
        weights={k:z[k] for k in z.files}
    rows = {r["id"]:r for r in doc["train"]}
    inner = set(model["configuration"]["inner_validation"])
    output=[]
    for entry in model["source"]:
        row=rows[entry["id"]]
        folder=ROOT/"training"/digest(row["id"])
        capture,teacher=(verify(folder/f"{p}.json") for p in ("capture","teacher"))
        assert (capture["fingerprint"],teacher["fingerprint"])==(entry["capture"],entry["teacher"])
        feature=folder/capture["archive"]
        assert sha(feature)==entry["archive_sha256"]
        i=capture["layers"].index(model["layer"])
        with np.load(feature,allow_pickle=False) as z:
            marker,end=z["marker"][:,i],z["end"][i]
        x=np.concatenate((marker,np.broadcast_to(end,marker.shape)),axis=1).astype(np.float32)
        prediction=((x-weights["mu"])/weights["sd"])@weights["w"]+weights["bias"]
        for j,(target,credit,raw) in enumerate(zip(teacher["levels"],teacher["credits"],prediction,strict=True),1):
            output.append(dict(id=row["original_id"],level=row["level"],position=j,n_steps=len(marker),
                               teacher_level=target,credit=credit,probe_raw=float(raw),
                               inner_validation_member=row["original_id"] in inner))
    assert len(output)==model["n_steps"]
    (HERE/"train_predictions.json").write_text(json.dumps(output,ensure_ascii=False)+"\n")

if __name__=="__main__":
    main()
