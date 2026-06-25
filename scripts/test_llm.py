"""Quick LLM smoke test."""
import sys
sys.path.insert(0, "src")

from praxis.llm.clinical_summarizer import ClinicalSummarizer
from praxis.llm.hallucination_detection import HallucinationDetector

# Extractive summarization
cs = ClinicalSummarizer(mode="extractive")
note = (
    "Patient presented with acute chest pain and shortness of breath. "
    "Vital signs showed tachycardia at 110 bpm and hypotension with systolic BP of 85. "
    "Labs revealed elevated troponin and lactate. "
    "Assessment indicates possible STEMI. "
    "Plan includes emergent catheterization and vasopressor support. "
    "Patient was intubated and placed on mechanical ventilation. "
    "Norepinephrine started at 0.1 mcg/kg/min."
)
r = cs.summarize(note)
print(f"Extractive summary ({r['output_length']} words, {r['compression_ratio']:.1f}x):")
print(f"  {r['summary'][:200]}")

# Hallucination detection
hd = HallucinationDetector()
report = hd.detect(
    "Patient has no fever and denies chest pain. Labs show normal troponin.",
    "Patient presents with fever and elevated troponin."
)
print(f"\nHallucination score: {report['overall_score']} ({report['status']})")
for c in report["checks"]:
    print(f"  {c['check']}: {c['score']} ({c['status']})")
