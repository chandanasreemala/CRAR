import json, sys
sys.path[:0] = ["/home/csmala/adaptive_rag/CRAR/crar_2stage_pipeline"]
from adaptive_retrieval import replay as R
S = "<scratch dir holding p4_out>"
live = R.read_jsonl(f"{S}/p4_out/qwen2.5-7b-first-answer-smoke/wqa/results.jsonl")
traces = {r["qid"]: r for r in R.read_jsonl("/home/csmala/adaptive_rag/SUNAR/crar_2stage_pipeline/calibration_runs/wqa_calibration/qwen2.5-7b-car/calibration/results.jsonl")}
print(f"{'q':2s} {'gold':22s} {'live answer':30s} {'stop':>4s} {'docs':>4s} {'abst':>4s} {'ok':>3s} | {'replay answer':30s} {'stop':>4s} {'docs':>4s} {'ok':>3s} | b1 same?")
tot = [0, 0, 0, 0]
for r in live:
    t = R.annotate(traces[r["qid"]])
    out = R.replay_stopping(t, lambda c: 0.0, float("-inf"), R.aware(R.select_first), skip_abstentions=True)
    b1_live = r["candidates"][0]["answer"]; b1_old = t[0]["answer"]
    print(f"{r['question_index']:2d} {r['gold_answers'][0][:22]:22s} {r['answer'][:30]!r:30s} {r['stopping_batch']:4d} {r['documents_processed']:4d} {r['abstained_batches']:4d} {int(r['accuracy']):3d} | "
          f"{out[0]['answer'][:30]!r:30s} {out[0]['batch_index']:4d} {out[1]:4d} {out[0]['label']:3d} | {R.same_answer(b1_live,b1_old) or b1_live==b1_old}")
    tot[0] += r["accuracy"]; tot[1] += r["documents_processed"]; tot[2] += out[0]["label"]; tot[3] += out[1]
n = len(live)
print(f"\nlive: Cover-EM {tot[0]}/{n}, mean docs {tot[1]/n:.1f} | replay of the saved traces: Cover-EM {tot[2]}/{n}, mean docs {tot[3]/n:.1f}")
print("stop reasons:", [r["stop_reason"] for r in live], "| splade searches:", [r["splade_searches"] for r in live])
for r in live:
    print(f"q{r['question_index']}: per-batch abstained =", [c["abstained"] for c in r["candidates"]], "conf =", [round(c["calibrated_confidence"],2) for c in r["candidates"]], f"elapsed {r['elapsed_seconds']:.0f}s")
