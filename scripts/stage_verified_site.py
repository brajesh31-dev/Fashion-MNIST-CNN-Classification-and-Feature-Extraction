"""Validate and stage only reviewed artifacts from the exact completed experiment."""
import hashlib
import json
import shutil
from pathlib import Path
import sys

CHECKPOINT = "653d9dcff8a033d9ac85bb75078b9723cb220ecf4c5da251ea7548980b18ef27"
HASHES = {
    "single/best.keras": CHECKPOINT,
    "single/browser-model.json": "d3ce52a02094c2052a4892d2c235cfbee5e0b867883bdb5886c26a138d7b86e1",
    "single/test_metrics.json": "5de41cd56c56c2509929c61e98c36310e6c94c8c2c8b695c30b574e699640c35",
    "single/history.json": "64830c84fafb62383b2f32c0417d0fb2bd91db80ab6fc6749cb4708cd5840b76",
    "double/history.json": "55d085bcc194226fe5cba3492f58493847b480e731e74679b7c640d58266fd89",
    "comparison.json": "27fb08df741d075f09becff669d251c4b31a45e86e20f6a24a10b886e934acfb",
    "single/error_summary.json": "700cbd94688ef982c120202b1a57a96ed0673f9e7628c57706154221a43bccf5",
}
EXPECTED = set(HASHES) | {"single/metadata.json","single/browser_parity.json","single/figures/training.png","single/figures/confusion.png","double/metadata.json","double/figures/training.png"}

def stage(source, output):
    source, output = Path(source), Path(output)
    root = Path(__file__).resolve().parents[1]
    actual = {str(p.relative_to(source).as_posix()) for p in source.rglob("*") if p.is_file()}
    if actual != EXPECTED or any(p.is_symlink() for p in source.rglob("*")):
        raise ValueError("Unexpected experiment files")
    for name, digest in HASHES.items():
        if hashlib.sha256((source/name).read_bytes()).hexdigest() != digest:
            raise ValueError("Integrity mismatch: "+name)
    parity=json.loads((source/"single/browser_parity.json").read_text())
    if parity["checkpoint_sha256"] != CHECKPOINT or parity["passed"] is not True:
        raise ValueError("Missing checkpoint parity")
    output.mkdir(parents=True, exist_ok=False)
    for name in ("index.html","styles.css","app.js","cnn.js"):
        shutil.copyfile(root/"website"/name,output/name)
    (output/"model").mkdir()
    shutil.copyfile(source/"single/browser-model.json",output/"model/browser-model.json")
    (output/"reports").mkdir()
    for original,name in [("single/test_metrics.json","test_metrics.json"),("single/history.json","standard_history.json"),("double/history.json","control_history.json"),("comparison.json","comparison.json"),("single/error_summary.json","error_summary.json")]:
        shutil.copyfile(source/original,output/"reports"/name)
    shutil.copyfile(root/"LICENSE",output/"LICENSE.txt")
    shutil.copyfile(root/"licenses/FASHION-MNIST-MIT.txt",output/"FASHION-MNIST-MIT.txt")
    # Only the reviewed deployment is indexable; source previews retain noindex.
    url = "https://brajesh31-dev.github.io/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/"
    index = output/"index.html"
    html = index.read_text(encoding="utf-8")
    marker = '<meta name="robots" content="noindex">'
    if html.count(marker) != 1:
        raise ValueError("Unexpected robots metadata")
    html = html.replace(marker, '<meta name="robots" content="index,follow">\n<link rel="canonical" href="'+url+'">\n<meta property="og:url" content="'+url+'">')
    index.write_text(html, encoding="utf-8")
    (output/"robots.txt").write_text("User-agent: *\nAllow: /\nSitemap: "+url+"sitemap.xml\n", encoding="utf-8")
    (output/"sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>'+url+'</loc></url></urlset>\n', encoding="utf-8")
    print("Verified exact model and report hashes; staged static interface without raw dataset or original notebook.")
if __name__=="__main__":
    stage(sys.argv[1],sys.argv[2])
