"""Verify local Markdown links and README fragment destinations."""
from pathlib import Path
import re
import sys
from urllib.parse import unquote
ROOT=Path(__file__).resolve().parents[1]
def anchors(text):
    result=set()
    for line in text.splitlines():
        m=re.match(r"^#{1,6}\s+(.+?)\s*#*\s*$",line)
        if m:
            slug=re.sub(r"[^\w\s-]","",m.group(1).lower()).replace(" ","-")
            result.add(slug)
    return result
def check():
    failures=[]
    count=0
    files=[p for p in ROOT.rglob("*.md") if not any(x in p.relative_to(ROOT).parts for x in (".git",".venv","runs","original","node_modules"))]
    for p in files:
        text=p.read_text(encoding="utf-8")
        targets=re.findall(r'\]\(([^\s)]+)\)',text)+re.findall(r'<(?:img|a)\b[^>]*(?:src|href)="([^"]+)"',text)
        for target in targets:
            if re.match(r"^[a-z][a-z0-9+.-]*:",target,re.I) or target.startswith("//"):
                continue
            path,_,fragment=target.partition("#")
            resolved=(p.parent/unquote(path)).resolve() if path else p
            if not resolved.is_relative_to(ROOT) or not resolved.exists():
                failures.append(f"{p.relative_to(ROOT)}: {target}")
            elif fragment and resolved.suffix.lower()==".md" and unquote(fragment) not in anchors(resolved.read_text(encoding="utf-8")):
                failures.append(f"{p.relative_to(ROOT)}: missing anchor {target}")
            count+=1
    print(f"Checked {count} local Markdown links across {len(files)} files.")
    if failures:
        print("\n".join(failures))
        return 1
    return 0
if __name__=="__main__":
    sys.exit(check())
