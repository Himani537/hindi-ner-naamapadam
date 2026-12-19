"""Builds (1) a fake naamapadam-format raw dataset (words/ner, incl. noise + leakage) and (2) a tiny random-weights model with a
locally trained tokenizer, so the WHOLE pipeline can be smoke-tested on CPU without Hub access. Not for scientific results."""
import json, os, random, sys
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/smoke"
os.makedirs(f"{OUT}/raw", exist_ok=True); rnd = random.Random(1)
PER = ["राम", "सीता", "मोहन", "अनिल", "सुनीता", "रवि कुमार", "अमिता शर्मा", "गीता"]
LOC = ["दिल्ली", "मुंबई", "जयपुर", "भारत", "नेपाल", "वाशिंगटन", "उत्तर प्रदेश"]
ORG = ["टाटा समूह", "रेलवे विभाग", "इसरो", "संयुक्त राष्ट्र", "रूसी व्यापार संघ"]
syl = ["क", "म", "ल", "न", "स", "त", "र", "प"]; mat = ["", "ा", "ि", "ी", "ु", "े", "ो"]
FILL = ["".join(rnd.choice(syl) + rnd.choice(mat) for _ in range(rnd.randint(2, 3))) for _ in range(300)]
TPL = [("{P} ने {L} में {O} से बैठक की ।", "PER LOC ORG"), ("{O} ने {L} में नया दफ्तर खोला ।", "ORG LOC"),
       ("{P} कल {L} जाएंगे ।", "PER LOC"), ("{F} {F2} {F3} आज {F4} हुआ ।", "")]
def make():
    t, kinds = rnd.choice(TPL)
    slots = dict(P=rnd.choice(PER), L=rnd.choice(LOC), O=rnd.choice(ORG), F=rnd.choice(FILL), F2=rnd.choice(FILL), F3=rnd.choice(FILL), F4=rnd.choice(FILL))
    words, ner = [], []
    for w in t.split():
        if w.startswith("{"):
            k = w[1]; val = slots[k]; ty = {"P": "PER", "L": "LOC", "O": "ORG"}.get(k)
            for j, x in enumerate(val.split()): words.append(x); ner.append("O" if not ty else ("B-" if j == 0 else "I-") + ty)
        else: words.append(w); ner.append("O")
    return dict(words=words, ner=ner)
def noisy(r):
    r = dict(words=r["words"], ner=list(r["ner"])); x = rnd.random()
    if x < .04:   # invalid BIO
        for i, t in enumerate(r["ner"]):
            if t.startswith("B-"): r["ner"][i] = "I-" + t[2:]; break
    elif x < .08: # type flip
        for i, t in enumerate(r["ner"]):
            if t.startswith("B-LOC"): r["ner"][i] = "B-ORG"; break
    elif x < .11: # missed entity
        r["ner"] = ["O"] * len(r["ner"])
    return r
test = [make() for _ in range(120)]
val = [noisy(make()) for _ in range(500)]; train = [noisy(make()) for _ in range(6000)]
train[:15] = [dict(t) for t in test[:15]]          # planted leakage train<-test
val[:10] = [dict(t) for t in test[15:25]]          # planted leakage val<-test
train[20:30] = [dict(v) for v in val[10:20]]       # planted overlap train<-val
LAB = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
def dump(name, rows, ints=False):
    with open(f"{OUT}/raw/hi_{name}.json", "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(dict(words=r["words"], ner=[LAB.index(t) for t in r["ner"]] if ints else r["ner"]), ensure_ascii=False) + "\n")
dump("train", train); dump("val", val, ints=True); dump("test", test)    # mix int/str tags to exercise the loader

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import INSTRUCTION
corpus = [" ".join(r["words"]) for r in train] + [INSTRUCTION, 'Sentence: JSON: {"entities": [{"text": "", "type": "PER"}]} ORG LOC []']
tk = Tokenizer(models.BPE()); tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); tk.decoder = decoders.ByteLevel()
tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=1200, special_tokens=["<|pad|>", "<|end|>", "<|user|>", "<|assistant|>"],
                                                    initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<|pad|>", eos_token="<|end|>")
tok.chat_template = ("{% for m in messages %}<|user|>\n{{ m['content'] }}<|end|>\n{% endfor %}{% if add_generation_prompt %}<|assistant|>\n{% endif %}")
torch.manual_seed(0)
cfg = Qwen2Config(vocab_size=len(tok), hidden_size=96, intermediate_size=192, num_hidden_layers=3, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=1024, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
m = Qwen2ForCausalLM(cfg); m.save_pretrained(f"{OUT}/tiny"); tok.save_pretrained(f"{OUT}/tiny")
print("assets ready:", OUT, "params:", sum(p.numel() for p in m.parameters()))
