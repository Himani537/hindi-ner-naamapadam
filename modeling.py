"""Model/precision helpers shared by training and inference."""
import torch

def pick_dtype(name="auto"):
    if name != "auto": return dict(fp32=torch.float32, fp16=torch.float16, bf16=torch.bfloat16)[name]
    if torch.cuda.is_available():
        use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
        return torch.bfloat16 if use_bf16 else torch.float16   # T4 (sm_75) -> fp16
    return torch.float32

def load_lm(name, dtype, quant4=False):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    kw = {}
    if torch.cuda.is_available(): kw["device_map"] = "cuda"
    if "gemma" in name.lower(): kw["attn_implementation"] = "eager"      # recommended for Gemma training
    if quant4:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    last = None
    for key in ("dtype", "torch_dtype"):          # `dtype` in new transformers, `torch_dtype` in older ones
        try: return AutoModelForCausalLM.from_pretrained(name, **{key: dtype}, **kw)
        except TypeError as e: last = e
    raise last
