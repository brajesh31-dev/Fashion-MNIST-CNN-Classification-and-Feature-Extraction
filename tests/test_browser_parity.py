import json
import shutil
import subprocess
from pathlib import Path
import numpy as np
import pytest
from src.model import build_model
from src.preprocessing import normalize_images
from src.export_browser import export_model

def test_browser_forward_matches_keras(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.fail("Node.js is required for browser inference parity")
    model = build_model(seed=42)
    raw = np.random.default_rng(42).integers(0,256,(2,28,28),dtype=np.uint8)
    expected = model(normalize_images(raw), training=False).numpy()
    payload = export_model(model, provenance={"kind":"synthetic_test_fixture"})
    fixture = tmp_path/"fixture.json"
    fixture.write_text(json.dumps({"model":payload,"pixels":raw.reshape(2,784).tolist()}))
    js = Path(__file__).resolve().parents[1]/"website/cnn.js"
    code = "const fs=require('fs');const cnn=require(process.argv[1]);const f=JSON.parse(fs.readFileSync(process.argv[2]));console.log(JSON.stringify(f.pixels.map(p=>cnn.predict(Uint8Array.from(p),f.model))));"
    result = subprocess.run([node,"-e",code,str(js),str(fixture)],capture_output=True,text=True,check=True,timeout=60)
    np.testing.assert_allclose(json.loads(result.stdout),expected,rtol=1e-4,atol=1e-5)

def test_browser_gradcam_matches_keras(tmp_path):
    from src.explain import gradcam
    node = shutil.which("node")
    if node is None:
        pytest.fail("Node.js required")
    model = build_model(seed=42)
    raw = np.random.default_rng(42).integers(0,256,(28,28),dtype=np.uint8)
    expected,_ = gradcam(model,raw,class_id=3)
    payload = export_model(model, provenance={"kind":"synthetic_test_fixture"})
    fixture=tmp_path/"gradcam.json"
    fixture.write_text(json.dumps({"model":payload,"pixels":raw.ravel().tolist()}))
    js=Path(__file__).resolve().parents[1]/"website/cnn.js"
    code="const fs=require('fs');const cnn=require(process.argv[1]);const f=JSON.parse(fs.readFileSync(process.argv[2]));const r=cnn.inspect(Uint8Array.from(f.pixels),f.model,3);console.log(JSON.stringify({heat:Array.from(r.heat),shapes:r.activations.map(a=>[a.height,a.width,a.channels])}));"
    result=subprocess.run([node,"-e",code,str(js),str(fixture)],capture_output=True,text=True,check=True,timeout=60)
    actual=json.loads(result.stdout)
    assert actual["shapes"]==[[26,26,32],[11,11,64],[3,3,64]]
    np.testing.assert_allclose(np.asarray(actual["heat"]).reshape(3,3),expected,rtol=1e-3,atol=1e-4)
