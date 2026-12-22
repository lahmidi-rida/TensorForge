from pathlib import Path
import csv,json
root=Path(__file__).resolve().parent
with (root/"curve.csv").open() as f:
    rows=list(csv.DictReader(f))
values=[float(v) for v in (root/"surface.csv").read_text().split()]
assert len(values)==4096 and len(rows)==41
page=(root/"template.html").read_text(encoding="utf8")
(root/"index.html").write_text(page.replace("/*CURVE*/",json.dumps(rows)).replace("/*GRID*/",json.dumps(values)),encoding="utf8")
