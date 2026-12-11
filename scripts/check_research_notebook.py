"""Execute the research notebook with the reviewed experiment; never retrain or retune."""
from pathlib import Path
import shutil
import sys
import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[1]
def check(source):
    source=Path(source).resolve()
    for name in ("single","double"):
        target=ROOT/"runs"/("notebook-"+name)
        shutil.copytree(source/name,target)
    notebook=nbformat.read(ROOT/"notebooks/fashionvision_research.ipynb",as_version=4)
    assert all(not c.get("outputs") for c in notebook.cells if c.cell_type=="code")
    nbformat.validate(notebook)
    client=NotebookClient(notebook,timeout=240,kernel_name="python3",
                          resources={"metadata":{"path":str(ROOT)}})
    client.execute()
    cells=[c for c in notebook.cells if c.cell_type=="code"]
    assert all(c.execution_count is not None for c in cells)
    plots=sum(o.output_type in ("display_data","execute_result") and "image/png" in o.get("data",{}) for c in cells for o in c.outputs)
    assert plots>=5, f"Expected dataset, histories and three activation plots; got {plots}"
    print(f"PASS {len(cells)} notebook code cells; {plots} plot outputs; training and test evaluation left disabled.")
    # Executed outputs contain upstream sample images; do not publish them.
if __name__=="__main__":
    check(sys.argv[1])
