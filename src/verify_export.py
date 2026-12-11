"""Check an exported trained checkpoint against the independent JavaScript implementation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import tensorflow as tf
from src.preprocessing import normalize_images

def verify(run):
    run=Path(run)
    checkpoint=run/"best.keras"
    export=json.loads((run/"browser-model.json").read_text())
    if export["provenance"]["checkpoint_sha256"] != hashlib.sha256(checkpoint.read_bytes()).hexdigest():
        raise ValueError("Export does not identify the checkpoint")
    model=tf.keras.models.load_model(checkpoint,safe_mode=True)
    raw=np.random.default_rng(42).integers(0,256,(8,28,28),dtype=np.uint8)
    expected=model(normalize_images(raw),training=False).numpy()
    js=Path(__file__).resolve().parents[1]/"website/cnn.js"
    code="const fs=require('fs');const cnn=require(process.argv[1]);const f=JSON.parse(fs.readFileSync(process.argv[2]));console.log(JSON.stringify(f.pixels.map(p=>cnn.predict(Uint8Array.from(p),f.model))));"
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"fixture.json"
        path.write_text(json.dumps({"model":export,"pixels":raw.reshape(-1,784).tolist()}))
        result=subprocess.run(["node","-e",code,str(js),str(path)],check=True,capture_output=True,text=True,timeout=60)
    actual=np.asarray(json.loads(result.stdout))
    np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-5)
    evidence={"checkpoint_sha256":export["provenance"]["checkpoint_sha256"],"synthetic_input_count":len(raw),
              "max_absolute_error":float(np.max(np.abs(actual-expected))),"rtol":1e-4,"atol":1e-5,"passed":True}
    (run/"browser_parity.json").write_text(json.dumps(evidence,indent=2))
    return evidence

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    print(json.dumps(verify(parser.parse_args().run),indent=2))
