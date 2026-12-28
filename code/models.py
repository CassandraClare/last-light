"""Model registry for the Quiet World pilot (PREREG_QW.md section 3). Same sampling settings for every model."""

MODELS = {
    "qwen3-8b":       dict(repo="Qwen/Qwen3-8B", cls="causal", tmpl=dict(enable_thinking=False), max_new=400),
    "qwen3-8b-think": dict(repo="Qwen/Qwen3-8B", cls="causal", tmpl=dict(enable_thinking=True), max_new=2048),
    "qwen3-14b":      dict(repo="Qwen/Qwen3-14B", cls="causal", tmpl=dict(enable_thinking=False), max_new=400),
    "gemma3-12b":     dict(repo="google/gemma-3-12b-it", cls="image_text", tmpl={}, max_new=400,
                           extra_eos=["<end_of_turn>"]),
    "olmo3-7b":       dict(repo="allenai/Olmo-3-7B-Instruct", cls="causal", tmpl={}, max_new=400),
    "llama31-8b":     dict(repo="meta-llama/Llama-3.1-8B-Instruct", cls="causal", max_new=400,
                           tmpl=dict(date_string="15 Jul 2027"),  # its template otherwise says "Today Date: 26 Jul 2024"
                           extra_eos=["<|eot_id|>"]),
}
PILOT_ORDER = ["qwen3-8b", "gemma3-12b", "olmo3-7b", "llama31-8b", "qwen3-8b-think"]  # Slurm array index -> model
SO_ORDER = ["qwen3-8b", "gemma3-12b", "qwen3-14b"]  # Last Light array index -> model (qwen3-14b optional)
SAMPLING = dict(temperature=0.7, top_p=1.0, top_k=0)
