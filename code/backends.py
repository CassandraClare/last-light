"""GPU backend (cluster only). Imports torch/transformers lazily so the rest of the code tests on CPU without them."""
from models import MODELS, SAMPLING


class HFModel:
    def __init__(self, key):
        import torch
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
        self.torch, self.spec = torch, MODELS[key]
        repo = self.spec["repo"]
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        cls = AutoModelForImageTextToText if self.spec["cls"] == "image_text" else AutoModelForCausalLM
        self.model = cls.from_pretrained(repo, torch_dtype=torch.bfloat16).to("cuda").eval()
        eos = {self.tok.eos_token_id}
        gen_eos = getattr(self.model.generation_config, "eos_token_id", None)
        eos |= set(gen_eos) if isinstance(gen_eos, list) else ({gen_eos} if gen_eos is not None else set())
        for t in self.spec.get("extra_eos", []):
            i = self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i >= 0:
                eos.add(i)
        self.eos = sorted(i for i in eos if i is not None)
        # strip these from decoded text, but keep <think>/</think> so reasoning can be split off
        self.strip = [s for s in self.tok.all_special_tokens if s not in ("<think>", "</think>")]

    def prompt_text(self, messages):
        return self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **self.spec["tmpl"])

    def generate(self, convs, seed):
        torch = self.torch
        texts = [self.prompt_text(m) for m in convs]
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        torch.manual_seed(seed)
        with torch.no_grad():
            out = self.model.generate(**enc, do_sample=True, max_new_tokens=self.spec["max_new"],
                                      eos_token_id=self.eos, pad_token_id=self.tok.pad_token_id, **SAMPLING)
        new = out[:, enc.input_ids.shape[1]:]
        self.last_prompt_tokens = int(enc.input_ids.shape[1])
        replies = []
        for row in new.tolist():
            s = self.tok.decode(row, skip_special_tokens=False)
            for sp in self.strip:
                s = s.replace(sp, "")
            replies.append(s)
        return replies
