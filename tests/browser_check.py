"""Check the static UI on Chromium with an explicit synthetic test fixture."""
import json
import os
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path
from urllib.request import urlopen
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
URL = os.environ.get("LIVE_URL", "http://127.0.0.1:8765/")
def png():
    def chunk(name, data):
        return struct.pack(">I",len(data))+name+data+struct.pack(">I",zlib.crc32(name+data))
    rows = b"".join(b"\x00"+bytes([200]*28) for _ in range(28))
    return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",28,28,8,0,0,0,0))+chunk(b"IDAT",zlib.compress(rows))+chunk(b"IEND",b"")
def fixture():
    # Test-only weights: deliberately simple, not a trained model or published artifact.
    from math import prod
    shapes = [([3,3,1,32],[32]),([3,3,32,64],[64]),([3,3,64,64],[64]),([576,64],[64]),([64,10],[10])]
    layers = [[{"shape":s,"values":[0]*prod(s)} for s in pair] for pair in shapes]
    layers[-1][1]["values"][2] = 2
    return {"format":"fashionvision-cnn-v1","normalization":"uint8_div_255",
            "classes":["T-shirt/top","Trouser","Pullover","Dress","Coat","Sandal","Shirt","Sneaker","Bag","Ankle boot"],
            "layers":layers,"provenance":{"kind":"trained_checkpoint","checkpoint_sha256":"0"*64,
            "metadata":{"normalization":"single","parameters":93322},"test_count":10000,"test_accuracy":0}}

server = subprocess.Popen([sys.executable,"-m","http.server","8765","--bind","127.0.0.1","--directory",str(ROOT/os.environ.get("SITE_ROOT","website"))],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
    for _ in range(50):
        try:
            with urlopen(URL,timeout=1):
                break
        except OSError:
            time.sleep(.2)
    else:
        raise RuntimeError("Preview server did not start")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for width,height in [(1280,800),(375,812)]:
            page = browser.new_page(viewport={"width":width,"height":height})
            errors = []
            page.on("pageerror",lambda error:errors.append(str(error)))
            page.goto(URL)
            assert page.locator("html").get_attribute("lang")=="en"
            assert page.locator("main").count()==1 and page.locator("h1").count()==1
            assert page.evaluate("""Array.from(document.querySelectorAll('input,select')).every(e => e.labels && e.labels.length > 0)"""), "Unlabeled form control"
            assert page.evaluate("""Array.from(document.querySelectorAll('[id]')).map(e=>e.id).length === new Set(Array.from(document.querySelectorAll('[id]')).map(e=>e.id)).size"""), "Duplicate IDs"
            if os.environ.get("BUNDLED_MODEL"):
                expect(page.locator('meta[name="robots"]')).to_have_attribute("content","index,follow")
                expect(page.locator('link[rel="canonical"]')).to_have_attribute("href","https://brajesh31-dev.github.io/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/")
                assert page.request.get(URL.rstrip("/")+"/sitemap.xml").ok
                assert page.request.get(URL.rstrip("/")+"/robots.txt").ok
            expect(page.locator("#predict")).to_be_disabled()
            expect(page.locator("#classes article")).to_have_count(10)
            page.locator("#layers button").nth(6).click()
            expect(page.locator("#layer-shape")).to_have_text("576")
            page.locator("#model").set_input_files({"name":"bad.json","mimeType":"application/json","buffer":b"{}"})
            expect(page.locator("#model-status")).to_contain_text("Model rejected")
            page.locator("#image").set_input_files({"name":"sample.png","mimeType":"image/png","buffer":png()})
            expect(page.locator("#image-status")).to_contain_text("784 grayscale pixels")
            expect(page.locator("#predict")).to_be_disabled()
            if os.environ.get("BUNDLED_MODEL"):
                page.locator("#bundled-model").click()
                expect(page.locator("#model-status")).to_contain_text("Verified experiment model loaded",timeout=15000)
                page.locator("#predict").click()
                expect(page.locator("#scores li")).to_have_count(10)
            page.locator("#model").set_input_files({"name":"synthetic-test-only.json","mimeType":"application/json","buffer":json.dumps(fixture()).encode()})
            expect(page.locator("#model-status")).to_contain_text("Compatible model loaded")
            page.locator("#predict").click()
            expect(page.locator("#prediction")).to_contain_text("Pullover")
            expect(page.locator("#scores li")).to_have_count(10)
            page.locator("#invert").check()
            expect(page.locator("#scores li")).to_have_count(0)
            page.locator("#predict").click()
            expect(page.locator("#scores li")).to_have_count(10)
            page.locator("#inspect").click()
            expect(page.locator("#activation-summary")).to_contain_text("conv_1")
            page.locator("#feature-layer").select_option("2")
            expect(page.locator("#activation-summary")).to_contain_text("3 × 3")
            page.locator("#attribution-class").select_option("3")
            expect(page.locator("#heat-summary")).to_contain_text("Dress")
            history={"accuracy":[.5,.6],"val_accuracy":[.4,.5],"loss":[1.2,1.0],"val_loss":[1.3,1.1]}
            page.locator("#history-file").set_input_files({"name":"fixture.json","mimeType":"application/json","buffer":json.dumps(history).encode()})
            expect(page.locator("#history-rows tr")).to_have_count(2)
            metrics={"accuracy":1,"test_count":10,"confusion_matrix":[[int(i==j) for j in range(10)] for i in range(10)]}
            page.locator("#metrics-file").set_input_files({"name":"fixture.json","mimeType":"application/json","buffer":json.dumps(metrics).encode()})
            expect(page.locator("#matrix-rows tr")).to_have_count(11)
            page.reload()
            if os.environ.get("CAPTURE_SCREENSHOTS"):
                out=ROOT/"browser-screenshots"
                out.mkdir(exist_ok=True)
                page.screenshot(path=str(out/f"fashionvision-{width}x{height}.png"),full_page=True)
            page.keyboard.press("Tab")
            expect(page.locator(".skip")).to_be_focused()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            page.set_viewport_size({"width":320,"height":720})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "320px reflow overflow"
            assert not errors, errors
            page.close()
            print(f"PASS {width}x{height}: file validation, synthetic inference, architecture, keyboard and overflow")
        browser.close()
finally:
    server.terminate()
    server.wait(timeout=10)
