"""Does `decflow do` choose the right command? 120 requests by a writer who had not seen the routes. Costs about $0.10."""
import json,os,subprocess,tempfile,re,sys,collections
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
HERE = Path(__file__).parent
D = HERE.parent / "target" / "release" / "decflow"
D = Path(sys.argv[1] if len(sys.argv) > 1 else D).resolve()
P = {
    "support_triage": {"team": "Which team should answer this mail?", "urgency": "Is it urgent?", "closed": "Can the case be closed?"},
    "invoice_check": {"expense": "What kind of expense is this?", "overdue": "Is it overdue?", "suspicious": "Does anything look suspicious?"},
    "cv_screen": {"years": "How many years of experience does the person have?", "licence": "Is there a nursing licence?", "leadership": "Is there leadership experience?"},
}
rows=[json.loads(l) for l in open(HERE / "routing.jsonl")]
def go(r):
    with tempfile.TemporaryDirectory() as t:
        d=Path(t)/".decflow/packs"; d.mkdir(parents=True)
        for n, asks in P.items():
            (d/f"{n}.toml").write_text(f'name = "{n}"\n' + "".join(f'[[checks]]\nkind = "noul"\nkey = "{k}"\ninstructions = "{q}"\n' for k, q in asks.items()))
        p = subprocess.Popen([D, "do", "--", r["request"]], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, cwd=t, env={**os.environ, "DECFLOW_HOME": t})
        p.stdin.write("Dear team, please see the attached invoice 4471."); p.stdin.close()
        f = p.stderr.readline().strip()  # the choice; the work itself is not needed
        p.kill(); p.wait()
        got="act" if "needs a tool or an agent" in f else "one_question" if f.startswith("decflow: is") else "writing" if f.startswith("decflow: ask") or "no fixed set" in f else "questions" if "(new:" in f else next((n for n in P if n in f),"ERR "+f)
        return got,0,f
with ThreadPoolExecutor(12) as p: res=list(p.map(go,rows))
c=collections.Counter()
for r,(g,code,f) in zip(rows,res):
    c[r["gold"],g==r["gold"]]+=1
    if g!=r["gold"]: print(r["gold"],"->",g,"|",r["request"],"|",f[:140])
print(sum(g==r["gold"] for r,(g,_,_) in zip(rows,res)),len(rows)); print(dict(c))
