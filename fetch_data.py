"""Download MT-Bench human and GPT-4 pairwise judgments from the Hugging Face dataset viewer into data/."""
import json, os, urllib.request

def get(u):
    return json.load(urllib.request.urlopen(u, timeout=60))

os.makedirs("data", exist_ok=True)
for split, out in (("human", "mtbench_human.json"), ("gpt4_pair", "mtbench_gpt4_pair.json")):
    rows = []
    for off in range(0, 3400, 100):
        d = get(f"https://datasets-server.huggingface.co/rows?dataset=lmsys/mt_bench_human_judgments&config=default&split={split}&offset={off}&length=100")
        r = [x["row"] for x in d["rows"]]
        if not r:
            break
        rows += r
    json.dump(rows, open("data/" + out, "w"))
    print(split, len(rows))
