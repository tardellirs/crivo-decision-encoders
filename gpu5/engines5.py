"""GPU-5 engines (README §20): same-interface comparators and best-case baselines behind common/engines.py's interface,
engine(state, questions) -> {question_key: answer}, plus batch_call(reqs) for run_requests.py --batch. Used as
`--engine engines5:<Class>` with this folder on PYTHONPATH. Every engine reads ALL options of a question in the model's
own way; anything it cannot read without dropping an option or cutting a label raises Unsupported (counted as wrong, as
in the paper). Each engine also has plan(state, questions) -> per question {"tokens", "limit", "status": fit |
truncated | unsupported, ...} that uses the tokenizer only (count_limits.py; no weights needed: load_model=0).

    BekkoEngine        hotchpotch/bekko-system-one-v0-{17m,68m,400m}: BekkoSentenceTransformer.predict (native typed
                       inputs; native adaptive budgeting and balanced query truncation, as released).
    DinahEngine        Lukitaduarte/dinah-1: experts.Dinah01 (code and calculator experts + encoder; 8,192 tokens, no
                       truncation: longer -> Unsupported, as its kit engine); score questions go to its native score head.
    GLiClassEngine     knowledgator GLiClass (uni-encoder): the gliclass library's own input format (labels, <<SEP>>,
                       task prompt = the question's instructions, text = rendered state), its default max_length 1,024,
                       classification_type "single-label" (softmax over the label logits). Labels cut by truncation ->
                       Unsupported; a cut text is counted as truncated.
    MBIEngine          answerdotai/ModernBERT-Large-Instruct: the authors' MMLU prompt (cookbook eval.py), letters read at
                       the [MASK] after "[unused0]" (P(letter) = P("X") + P(" X"), as eval.py); 8,192 tokens, no
                       truncation.
    UniMCEngine        IDEA-CCNL/Erlangshen-UniMC-Albert-235M-English: fengshen's UniMC encoding re-implemented verbatim
                       (options as [MASK]-prefixed blocks that do not attend to each other, own position ids, "yes"
                       logit at each [MASK], softmax over the sequence); 512 tokens with its own truncation (options
                       halved by characters until they fit in 480 tokens, then the text cut at the end).
    NLIWindowEngine    zero-shot NLI cross-encoder (DeBERTa-v3-large zs-v2, BART-large-MNLI) with the premise split into
                       windows (no truncation): entailment logit per (window, option), MAX over windows per option,
                       softmax across options. A premise that fits one window gives exactly NLIEngine's input.
    ChatLetterEngine   instruction-tuned causal LM with its chat template; the option letter's next-token probability
                       after the generation prompt, averaged over k cyclic option orders (shifts round(s*n/k)).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from engines import (SYMBOLS, NLIEngine, Unsupported, _device, answer_from_probs, options_of, render,  # noqa: E402
                     softmax)


def _flag(x) -> bool:
    return str(x).lower() in ("1", "true", "yes", "on")


def _snap(repo, revision=None, patterns=None):
    p = Path(repo)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo, revision=revision, allow_patterns=patterns))


def _sync(torch_mod, dev):
    if str(dev).startswith("cuda"):
        torch_mod.cuda.synchronize()


class _Base:
    """__call__ through batch_call, so latency and batched runs share one code path."""
    dev = "cpu"

    def __call__(self, state, questions):
        r = self.batch_call([(state, questions)])[0]
        if isinstance(r, Exception):
            raise r
        return r

    def sync(self):
        import torch
        _sync(torch, self.dev)


def score_levels(q):
    c = q["criteria"]
    return list(c.values()) if isinstance(c, dict) else list(c)


# --------------------------------------------------------------------------------------------------------- Bekko
class BekkoEngine(_Base):
    """Native Bekko v0 inputs: state_json = json.dumps(state); one decision per question with instructions_json, and
    criteria [{id, description_json, value}]. choice: id = option key, description = its criteria value (the key when
    empty); noul: ids true/false with the question's own descriptions, else the generic "Yes." / "No." (pre-registered:
    the plain descriptions that matched or beat authored ones in our earlier Bekko study); score: ids "0".."n-1" with
    numeric value = level index. Bekko reads each candidate as its own branch over a shared query prefix (a per-option
    reader) and truncates long queries natively (balanced, query cap 7,997, candidate cap 3,800 tokens)."""

    QUERY_CAP, DOC_CAP = 7997, 3800

    def __init__(self, model="hotchpotch/bekko-system-one-v0-68m", revision=None, device=None, batch_size=128,
                 token_budget=64000, load_model="1", **_):
        self.dev = _device(device)
        self.bs, self.budget = int(batch_size), int(token_budget)
        self.name = f"bekko:{model}" + (f"@{revision[:8]}" if revision else "")
        self.model_id, self.revision = model, revision
        self.m = None
        if _flag(load_model):
            from transformers.dynamic_module_utils import get_class_from_dynamic_module
            Cls = get_class_from_dynamic_module("inference_v0.BekkoSentenceTransformer", model, revision=revision)
            self.m = Cls(model, trust_remote_code=True, device=self.dev, revision=revision)

    @staticmethod
    def native(state, questions):
        decs = []
        for k, q in questions.items():
            d = {"id": str(k), "kind": "judgment", "type": q["type"],
                 "instructions_json": json.dumps(q.get("instructions") or "", ensure_ascii=False),
                 "system_prompt": "", "documents": [], "scoring": None}
            if q["type"] == "choice":
                d["criteria"] = [{"id": str(c), "description_json": json.dumps(v if v not in (None, "") else str(c), ensure_ascii=False),
                                  "value": None} for c, v in q["criteria"].items()]
            elif q["type"] == "noul":
                c = q.get("criteria") or {}
                f, t = c.get("false"), c.get("true")
                d["criteria"] = [{"id": "false", "description_json": json.dumps(f if f not in (None, "") else "No.", ensure_ascii=False), "value": None},
                                 {"id": "true", "description_json": json.dumps(t if t not in (None, "") else "Yes.", ensure_ascii=False), "value": None}]
            elif q["type"] == "score":
                d["criteria"] = [{"id": str(i), "description_json": json.dumps(v, ensure_ascii=False), "value": i}
                                 for i, v in enumerate(score_levels(q))]
            else:
                raise Unsupported(f"question type {q['type']}")
            decs.append(d)
        return {"state_json": json.dumps(state, ensure_ascii=False), "decisions": decs}

    @staticmethod
    def back(questions, res):
        out = {}
        for k, q in questions.items():
            r = res[str(k)]
            if q["type"] == "noul":
                out[k] = {"type": "noul", "noul": float(r["probability_yes"])}
            elif q["type"] == "choice":
                keys = list(q["criteria"])
                p = [float(r["probabilities"][str(c)]) for c in keys]
                out[k] = answer_from_probs(q, keys, p)
            else:
                keys = [str(i) for i in range(len(score_levels(q)))]
                out[k] = answer_from_probs(q, keys, [float(r["probabilities"][c]) for c in keys])
        return out

    def batch_call(self, reqs):
        nat, outs = [], [None] * len(reqs)
        for i, (state, qs) in enumerate(reqs):
            try:
                nat.append((i, self.native(state, qs)))
            except Unsupported as e:
                outs[i] = e
        if nat:
            try:
                res = self.m.predict([x for _, x in nat], batch_size=self.bs, token_budget=self.budget, show_progress_bar=False)
            except ValueError:   # isolate the request the native validator rejects
                res = []
                for _, x in nat:
                    try:
                        res.append(self.m.predict([x], batch_size=self.bs, token_budget=self.budget, show_progress_bar=False)[0])
                    except ValueError as e:
                        res.append(Unsupported(f"bekko: {e}"))
            for (i, _), r in zip(nat, res):
                outs[i] = r if isinstance(r, Exception) else self.back(reqs[i][1], r)
        return outs

    def plan(self, state, questions, tok=None):
        """Approximate: query = instructions + state as rendered by Bekko, candidates = descriptions; Bekko's adaptive
        budget lends unused capacity, so a query is 'truncated' only above QUERY_CAP or when query + longest candidate
        exceed the context (7,999)."""
        tok = tok or self._tok()
        nat = self.native(state, questions)
        out = {}
        st = len(tok(nat["state_json"], add_special_tokens=False)["input_ids"])
        for d in nat["decisions"]:
            ins = len(tok(d["instructions_json"], add_special_tokens=False)["input_ids"])
            cand = max(len(tok(c["description_json"], add_special_tokens=False)["input_ids"]) for c in d["criteria"]) + 8
            qn = st + ins + 8
            status = "truncated" if (qn > self.QUERY_CAP or qn + cand > 7999 or cand > self.DOC_CAP) else "fit"
            out[d["id"]] = {"tokens": qn + cand, "limit": 7999, "status": status}
        return out

    def _tok(self):
        if getattr(self, "_t", None) is None:
            from transformers import AutoTokenizer
            p = _snap(self.model_id, self.revision, ["0_BekkoInference/tokenizer/*"])
            self._t = AutoTokenizer.from_pretrained(str(p / "0_BekkoInference" / "tokenizer"))
        return self._t


# --------------------------------------------------------------------------------------------------------- Dinah-1
class DinahEngine(_Base):
    """experts.Dinah01 from the model repository (as its kit engine: tools code,calculator; torch backend; calibrated).
    batch_call = Dinah01.predict per request for the experts, then ONE encoder.predict over the remaining questions of
    all requests in the chunk, length-sorted (only batch composition differs from predict, i.e. padding). A request
    with an encoder question above 8,192 tokens is Unsupported (Dinah01.predict raises RequestTooLong for it), unless
    the experts settle all of its questions. Score questions use Dinah's native score head (its kit engine refuses
    them; the model supports them: dinah.py QUESTION_TYPES)."""

    FILES = ["*.json", "*.py", "model.safetensors", "onnx/model_int8.onnx", "calculator/*", "LICENSE"]

    def __init__(self, model="Lukitaduarte/dinah-1", revision="b518a5e773597a00b13cfdae928ca1fd65c208f1", device=None,
                 dtype=None, batch_size=64, tools="code,calculator", load_model="1", **_):
        path = _snap(model, revision, self.FILES if _flag(load_model) else ["*.json", "*.py", "tokenizer*", "special_tokens_map.json"])
        sys.path.insert(0, str(path))
        for m in ("dinah", "experts", "tools"):
            sys.modules.pop(m, None)
        import dinah  # noqa: E402
        self.D = dinah
        self.path, self.bs = path, int(batch_size)
        self.dev = _device(device)
        self.name = f"dinah:{model}" + (f"@{revision[:8]}" if revision else "") + (f" tools={tools}" if tools else "")
        self.m = None
        if _flag(load_model):
            import experts  # noqa: E402
            self.m = experts.Dinah01.from_pretrained(str(path), device=self.dev, dtype=dtype, tools=tools, backend="torch")
            self.enc = self.m.encoder
        else:
            self.enc = dinah._Base(path)

    @staticmethod
    def wire(q):
        """Dinah's question dict (choice {label: desc}, noul {true, false}, score [levels])."""
        if q["type"] == "score":
            return {**q, "criteria": score_levels(q)}
        return q

    def _options(self, q):
        if q["type"] == "choice":
            return [d if d is not None else label for label, d in q["criteria"].items()]
        if q["type"] == "noul":
            c = q.get("criteria") or {}
            return [c.get("false") or "The statement above is false.", c.get("true") or q.get("instructions")]
        return score_levels(q)

    def batch_call(self, reqs):
        outs, todo = [None] * len(reqs), []
        for i, (state, qs) in enumerate(reqs):
            qs = {k: self.wire(q) for k, q in qs.items()}
            settled = {}
            for ex in self.m.experts:
                settled.update(ex(state, {k: q for k, q in qs.items() if k not in settled}))
            rest = [k for k in qs if k not in settled]
            bad = None
            for k in rest:
                try:
                    ids, _ = self.enc._encode(qs[k].get("instructions"), state, self._options(qs[k]))
                except self.D.RequestTooLong as e:
                    bad = Unsupported(f"context window: {e}"); break
                todo.append((len(ids), i, k, {**qs[k], "state": state}))
            if bad is not None:
                todo = [t for t in todo if t[1] != i]
                outs[i] = bad
                continue
            outs[i] = settled
        todo.sort(key=lambda t: t[0])
        ans = self.enc.predict([t[3] for t in todo], batch_size=self.bs) if todo else []
        for (_, i, k, _), a in zip(todo, ans):
            outs[i][k] = a
        for i, (state, qs) in enumerate(reqs):
            if isinstance(outs[i], dict):
                outs[i] = {k: self._fix(q, outs[i][k]) for k, q in qs.items()}
        return outs

    @staticmethod
    def _fix(q, a):
        a = {k: v for k, v in a.items() if k != "confidence"}
        if q["type"] == "score":
            a["probabilities"] = {str(k): float(v) for k, v in a["probabilities"].items()}
        return a

    def plan(self, state, questions):
        out = {}
        for k, q in questions.items():
            q = self.wire(q)
            try:
                ids, _ = self.enc._encode(q.get("instructions"), state, self._options(q))
                out[k] = {"tokens": len(ids), "limit": self.enc.max_length, "status": "fit"}
            except self.D.RequestTooLong as e:
                out[k] = {"tokens": int(str(e).split("needs ")[1].split(" ")[0]), "limit": self.enc.max_length, "status": "unsupported"}
        return out


# --------------------------------------------------------------------------------------------------------- GLiClass
class GLiClassEngine(_Base):
    def __init__(self, model="knowledgator/gliclass-instruct-large-v1.0", revision=None, device=None, max_length=1024,
                 batch_size=16, bf16="1", load_model="1", **_):
        import torch
        from transformers import AutoTokenizer
        self.torch, self.dev = torch, _device(device)
        self.max_length, self.bs = int(max_length), int(batch_size)
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        self.bf16 = _flag(bf16) and self.dev == "cuda"
        self.name = f"gliclass:{model}@len{self.max_length}"
        self.model = None
        from gliclass.pipeline import UniEncoderZeroShotClassificationPipeline as Pipe
        if _flag(load_model):
            from gliclass import GLiClassModel
            self.model = GLiClassModel.from_pretrained(model, revision=revision).to(self.dev).eval()
            assert self.model.config.architecture_type == "uni-encoder", self.model.config.architecture_type
            self.pipe = Pipe(self.model, self.tok, max_length=self.max_length, classification_type="single-label",
                             device=self.dev, progress_bar=False)
            self.cls_id = self.model.config.class_token_index
        else:
            from transformers import AutoConfig
            cfg = json.load(open(_snap(model, revision, ["config.json"]) / "config.json"))
            self.cls_id = cfg["class_token_index"]

            class _Stub:   # the pipeline's prepare_input only needs config.prompt_first
                class config:
                    prompt_first = cfg.get("prompt_first", True)
                device = "cpu"
                to = eval = lambda self, *a, **k: self
            self.pipe = Pipe.__new__(Pipe)
            self.pipe.model, self.pipe.tokenizer, self.pipe.max_length = _Stub(), self.tok, self.max_length
            self.pipe.label_token, self.pipe.sep_token, self.pipe.example_token = "<<LABEL>>", "<<SEP>>", "<<EXAMPLE>>"
            self.pipe.device = "cpu"

    def _items(self, state, qs):
        text = render(state) or "(empty)"
        for k, q in qs.items():
            keys, labels = options_of(q)
            yield k, q, keys, labels, text, render(q.get("instructions"))

    def _check(self, ids_row, n):
        """labels survive when all n class tokens are in the (possibly truncated) input."""
        return sum(1 for t in ids_row if t == self.cls_id) >= n

    def batch_call(self, reqs):
        torch = self.torch
        items, outs = [], [dict() for _ in reqs]
        for ri, (state, qs) in enumerate(reqs):
            for k, q, keys, labels, text, prompt in self._items(state, qs):
                full = self.pipe.prepare_input(text, labels, None, prompt or None)
                items.append((len(full), ri, k, q, keys, labels, text, prompt))
        items.sort(key=lambda x: x[0])
        bad = {}
        for s in range(0, len(items), self.bs):
            ch = [x for x in items[s:s + self.bs] if x[1] not in bad]
            if not ch:
                continue
            enc = self.pipe.prepare_inputs([x[6] for x in ch], [x[5] for x in ch], same_labels=False, prompt=[x[7] or None for x in ch])
            keep = []
            for j, x in enumerate(ch):
                if self._check(enc["input_ids"][j].tolist(), len(x[5])):
                    keep.append(j)
                else:
                    bad[x[1]] = Unsupported(f"labels of question {x[2]!r} do not fit in max_length={self.max_length}")
            if not keep:
                continue
            if len(keep) < len(ch):
                ch = [ch[j] for j in keep]
                enc = self.pipe.prepare_inputs([x[6] for x in ch], [x[5] for x in ch], same_labels=False, prompt=[x[7] or None for x in ch])
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
                lg = self.model(**enc, max_num_classes=max(len(x[5]) for x in ch)).logits.float()
            for j, x in enumerate(ch):
                p = torch.softmax(lg[j, :len(x[5])].double(), -1).tolist()
                outs[x[1]][x[2]] = answer_from_probs(x[3], x[4], p)
        return [bad.get(i, o) for i, o in enumerate(outs)]

    def plan(self, state, questions):
        out = {}
        for k, q, keys, labels, text, prompt in self._items(state, questions):
            full = self.tok(self.pipe.prepare_input(text, labels, None, prompt or None))["input_ids"]
            n = len(full)
            if not self._check(full[:self.max_length], len(labels)):
                status = "unsupported"
            else:
                status = "truncated" if n > self.max_length else "fit"
            out[k] = {"tokens": n, "limit": self.max_length, "status": status}
        return out


# --------------------------------------------------------------------------------------------------------- ModernBERT-Instruct
class MBIEngine(_Base):
    PREFIX = ("You will be given a question as well as a list of options. "
              "Read the question carefully and select the right answer from the list.\nQUESTION:\n")

    def __init__(self, model="answerdotai/ModernBERT-Large-Instruct", revision=None, device=None, max_length=8192,
                 token_budget=65536, batch_size=64, load_model="1", **_):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        self.torch, self.dev = torch, _device(device)
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        self.max_length, self.budget, self.bs = int(max_length), int(token_budget), int(batch_size)
        self.letters = []   # (symbol, [token ids]) for every symbol whose bare or space-prefixed form is one token
        for s in SYMBOLS:
            ids = [t[0] for t in (self.tok(v, add_special_tokens=False)["input_ids"] for v in (s, " " + s)) if len(t) == 1]
            if not ids:
                break
            self.letters.append((s, ids))
        self.name = f"mbi:{model}"
        self.model = None
        if _flag(load_model):
            self.model = AutoModelForMaskedLM.from_pretrained(model, revision=revision,
                                                              dtype=torch.bfloat16 if self.dev == "cuda" else torch.float32).to(self.dev).eval()

    def prompt(self, state, q, texts):
        body = (render(state) + "\n\n" + render(q.get("instructions"))).strip()
        opts = "".join(f"- {self.letters[i][0]}: {t}\n" for i, t in enumerate(texts))
        return self.PREFIX + body + "\nCHOICES:\n" + opts + "\nANSWER:\nAnswer: [unused0] [MASK]"

    def _jobs(self, reqs, bad):
        jobs = []
        for ri, (state, qs) in enumerate(reqs):
            for k, q in qs.items():
                keys, texts = options_of(q)
                if len(texts) > len(self.letters):
                    bad[ri] = Unsupported(f"{len(texts)} options > {len(self.letters)} single-token letters"); break
                ids = self.tok(self.prompt(state, q, texts))["input_ids"]
                if len(ids) > self.max_length:
                    bad[ri] = Unsupported(f"prompt of {len(ids)} tokens > {self.max_length}"); break
                jobs.append((ri, k, q, keys, ids))
        return [j for j in jobs if j[0] not in bad]

    def batch_call(self, reqs):
        torch = self.torch
        bad, outs = {}, [dict() for _ in reqs]
        jobs = sorted(self._jobs(reqs, bad), key=lambda j: len(j[4]))
        pad = self.tok.pad_token_id
        i = 0
        while i < len(jobs):
            j = i + 1
            while j < len(jobs) and len(jobs[j][4]) * (j - i + 1) <= self.budget and j - i < self.bs:
                j += 1
            ch = jobs[i:j]; L = max(len(c[4]) for c in ch)
            ids = torch.full((len(ch), L), pad, dtype=torch.long); mask = torch.zeros_like(ids)
            for r, c in enumerate(ch):
                ids[r, :len(c[4])] = torch.tensor(c[4]); mask[r, :len(c[4])] = 1
            with torch.no_grad():
                lg = self.model(input_ids=ids.to(self.dev), attention_mask=mask.to(self.dev)).logits
            for r, c in enumerate(ch):
                pos = max(p for p, t in enumerate(c[4]) if t == self.tok.mask_token_id)
                pr = lg[r, pos].float().softmax(-1)
                n = len(c[3])
                p = [float(sum(pr[t] for t in self.letters[o][1])) for o in range(n)]
                outs[c[0]][c[1]] = answer_from_probs(c[2], c[3], p)
            i = j
        return [bad.get(i, o) for i, o in enumerate(outs)]

    def plan(self, state, questions):
        out = {}
        for k, q in questions.items():
            keys, texts = options_of(q)
            if len(texts) > len(self.letters):
                out[k] = {"tokens": None, "limit": self.max_length, "status": "unsupported", "why": "letters"}; continue
            n = len(self.tok(self.prompt(state, q, texts))["input_ids"])
            out[k] = {"tokens": n, "limit": self.max_length, "status": "unsupported" if n > self.max_length else "fit"}
        return out


# --------------------------------------------------------------------------------------------------------- UniMC
class UniMCEngine(_Base):
    """fengshen/models/unimc/modeling_unimc.py UniMCDataset.encode (used_mask=False), collate_fn, UniMCModel.forward and
    UniMCPredict.predict, re-implemented with transformers' AlbertForMaskedLM (the English checkpoint is plain ALBERT
    MLM weights). Item: texta = rendered state, question = the question's instructions, choice = option texts."""

    def __init__(self, model="IDEA-CCNL/Erlangshen-UniMC-Albert-235M-English", revision=None, device=None, max_length=512,
                 batch_size=16, bf16="1", load_model="1", **_):
        import torch
        from transformers import AlbertTokenizer
        self.torch, self.dev = torch, _device(device)
        self.tok = AlbertTokenizer.from_pretrained(model, revision=revision)
        self.max_length, self.bs = int(max_length), int(batch_size)
        self.yes = self.tok.encode("yes")[1]
        self.bf16 = _flag(bf16) and self.dev == "cuda"
        self.name = f"unimc:{model}"
        self.model = None
        if _flag(load_model):
            from transformers import AlbertForMaskedLM
            self.model = AlbertForMaskedLM.from_pretrained(model, revision=revision).to(self.dev).eval()

    def encode(self, texta, question, choice):
        """UniMCDataset.encode for one item; returns None when the options cannot be placed (Unsupported)."""
        np = __import__("numpy")
        tok, L = self.tok, self.max_length
        orig = list(choice)
        choice = list(choice)
        while len(tok.encode("[MASK]".join(choice))) > L - 32:
            choice = [c[:int(len(c) / 2)] for c in choice]
        if question:
            s = "[MASK]" + "[MASK]".join(choice) + "[SEP]" + question + "[SEP]" + texta
        else:
            s = "[MASK]" + "[MASK]".join(choice) + "[SEP]" + texta
        e = tok(s, max_length=L, padding="max_length", truncation="longest_first")
        ids, am = e["input_ids"], e["attention_mask"]
        n_real = sum(am)
        full_len = len(tok(s)["input_ids"])
        qlen = 1
        label_idx = [qlen]
        for c in choice:
            label_idx.append(label_idx[-1] + len(tok.encode(c, add_special_tokens=False)) + 1)
        if label_idx[-1] >= n_real or any(ids[i] != tok.mask_token_id for i in label_idx[:-1]):
            return None
        tt = ([0] * qlen + [1] * (label_idx[-1] - label_idx[0] + 1) + [0] * L)[:L]
        att = np.tile(np.array(am)[None, :], (L, 1))
        att[qlen:label_idx[-1], qlen:label_idx[-1]] = 0
        for i in range(len(label_idx) - 1):
            att[label_idx[i]:label_idx[i + 1], label_idx[i]:label_idx[i + 1]] = 1
        qpos = list(range(qlen))
        lpos = list(range(qlen, label_idx[-1]))
        for i in range(len(label_idx) - 1):
            lpos[label_idx[i] - qlen:label_idx[i + 1] - qlen] = list(range(qlen, qlen + label_idx[i + 1] - label_idx[i]))
        mx = max(lpos)
        tpos = list(range(mx + 1, L + mx + 1 - label_idx[-1]))
        pos = (qpos + lpos + tpos)[:L]
        clsmask = np.zeros(L); clsmask[label_idx[:-1]] = 10000; clsmask -= 10000
        m = n_real
        return {"input_ids": ids[:m], "token_type_ids": tt[:m], "attention_mask": att[:m, :m], "position_ids": pos[:m],
                "clslabels_mask": clsmask[:m], "label_idx": label_idx[:-1], "truncated": full_len > L,
                "halved": choice != orig}

    def _item(self, state, q):
        keys, texts = options_of(q)
        return keys, self.encode(render(state) or "(empty)", render(q.get("instructions")), texts)

    def batch_call(self, reqs):
        torch = self.torch
        items, bad, outs = [], {}, [dict() for _ in reqs]
        for ri, (state, qs) in enumerate(reqs):
            for k, q in qs.items():
                keys, e = self._item(state, q)
                if e is None:
                    bad[ri] = Unsupported(f"options of question {k!r} do not fit in {self.max_length} tokens"); break
                items.append((ri, k, q, keys, e))
        items = sorted([x for x in items if x[0] not in bad], key=lambda x: len(x[4]["input_ids"]))
        for s in range(0, len(items), self.bs):
            ch = items[s:s + self.bs]
            B, T = len(ch), max(len(x[4]["input_ids"]) for x in ch)
            ids = torch.zeros((B, T), dtype=torch.long); tt = torch.zeros_like(ids); pos = torch.zeros_like(ids)
            att = torch.zeros((B, T, T)); cm = torch.full((B, T), -10000.0)
            for b, x in enumerate(ch):
                e = x[4]; n = len(e["input_ids"])
                ids[b, :n] = torch.tensor(e["input_ids"]); tt[b, :n] = torch.tensor(e["token_type_ids"])
                pos[b, :n] = torch.tensor(e["position_ids"]); att[b, :n, :n] = torch.tensor(e["attention_mask"], dtype=torch.float)
                cm[b, :n] = torch.tensor(e["clslabels_mask"], dtype=torch.float)
            ext = (1.0 - att[:, None, :, :]) * torch.finfo(torch.float32).min   # the 3-D mask as BERT's extended additive mask
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
                lg = self.model(input_ids=ids.to(self.dev), attention_mask=ext.to(self.dev), token_type_ids=tt.to(self.dev),
                                position_ids=pos.to(self.dev)).logits
            cls = lg[:, :, self.yes].float() + cm.to(self.dev)
            sm = torch.softmax(cls, dim=-1)
            for b, x in enumerate(ch):
                p = [float(sm[b, i]) for i in x[4]["label_idx"]]
                outs[x[0]][x[1]] = answer_from_probs(x[2], x[3], p)
        return [bad.get(i, o) for i, o in enumerate(outs)]

    def plan(self, state, questions):
        out = {}
        for k, q in questions.items():
            keys, e = self._item(state, q)
            out[k] = ({"tokens": None, "limit": self.max_length, "status": "unsupported"} if e is None else
                      {"tokens": len(e["input_ids"]), "limit": self.max_length,
                       "status": "truncated" if (e["truncated"] or e["halved"]) else "fit", "options_halved": e["halved"]})
        return out


# --------------------------------------------------------------------------------------------------------- NLI windows
class NLIWindowEngine(NLIEngine):
    """NLIEngine (same template, entailment index, bf16 option, batch size) without premise truncation: the premise is
    split into consecutive token windows of W = max_length - (longest hypothesis of the question) - n_special tokens,
    overlapping by min(64, W/2) tokens; every (window, option) pair is scored; option score = MAX entailment logit over
    windows (pre-registered; see README §20); softmax across options. One window <=> NLIEngine's exact input. Refused
    (Unsupported) only when a hypothesis alone fills max_length (as NLIEngine) or a question needs > max_pairs pairs."""

    def __init__(self, model: str, overlap=64, max_pairs=50000, load_model="1", **kw):
        if _flag(load_model):
            super().__init__(model, **kw)
        else:
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(model)
            self.max_length = int(kw.get("max_length", 512)); self.bs = int(kw.get("batch_size", 32))
        self.overlap, self.max_pairs = int(overlap), int(max_pairs)
        self.n_special = len(self.tok("a", "b")["input_ids"]) - len(self.tok("a", add_special_tokens=False)["input_ids"]) \
            - len(self.tok("b", add_special_tokens=False)["input_ids"])
        self.name = f"nli-win:{model}@{self.max_length}/ov{self.overlap}/max"

    def windows(self, prem, hyps):
        enc = self.tok(prem, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        hl = max(len(self.tok(h, add_special_tokens=False)["input_ids"]) for h in hyps)
        W = self.max_length - hl - self.n_special
        if W < 1:                       # the hypothesis alone fills the context: NLIEngine refuses it too
            return None, hl
        if len(offs) <= W:
            return [prem], hl
        ov = min(self.overlap, W // 2)  # a long hypothesis leaves a short window: keep the stride >= W/2
        if (len(offs) - ov) / max(1, W - ov) * len(hyps) > self.max_pairs:
            return "too_many", hl
        out, s = [], 0
        while True:
            e = min(s + W, len(offs))
            out.append(prem[offs[s][0]:offs[e - 1][1]])
            if e == len(offs):
                break
            s = e - ov
        return out, hl

    def __call__(self, state, questions):
        torch = self.torch
        prem = render(state) or "(empty)"
        out = {}
        for k, q in questions.items():
            keys, texts = options_of(q)
            hyps = [self._hyp(q, t) for t in texts]
            wins, _ = self.windows(prem, hyps)
            if wins is None:
                raise Unsupported(f"option of question {k!r} longer than max_length={self.max_length}")
            if wins == "too_many":
                raise Unsupported(f"question {k!r} needs more than {self.max_pairs} (window, option) pairs")
            pairs = [(w, h) for h in hyps for w in wins]
            sc = []
            for i in range(0, len(pairs), self.bs):
                ch = pairs[i:i + self.bs]
                enc = self.tok([p for p, _ in ch], [h for _, h in ch], truncation="only_first", max_length=self.max_length,
                               padding=True, return_tensors="pt").to(self.dev)
                with torch.no_grad():
                    sc += self.model(**enc).logits.float()[:, self.ent].tolist()
            nw = len(wins)
            best = [max(sc[j * nw:(j + 1) * nw]) for j in range(len(hyps))]
            out[k] = answer_from_probs(q, keys, softmax(best))
        return out

    def batch_call(self, reqs):
        out = []
        for st, qs in reqs:
            try:
                out.append(self(st, qs))
            except Unsupported as e:
                out.append(e)
        return out

    def plan(self, state, questions):
        prem = render(state) or "(empty)"
        out = {}
        for k, q in questions.items():
            keys, texts = options_of(q)
            hyps = [self._hyp(q, t) for t in texts]
            wins, hl = self.windows(prem, hyps)
            n = len(self.tok(prem, add_special_tokens=False)["input_ids"])
            bad = wins is None or wins == "too_many"
            out[k] = {"tokens": n + hl + self.n_special, "limit": self.max_length, "windows": None if bad else len(wins),
                      "pairs": None if bad else len(wins) * len(hyps), "options": len(hyps),
                      "status": "unsupported" if bad else ("truncated_in_original" if len(wins) > 1 else "fit")}
        return out


# --------------------------------------------------------------------------------------------------------- chat LLM
class ChatLetterEngine(_Base):
    """Causal LM read at the first answer position of its chat template (add_generation_prompt; Qwen3: thinking off).
    P(option) = softmax over the option letters' next-token logits; k orders = cyclic shifts by round(s*n/k),
    s = 0..k-1 (distinct; n = 2 gives the swap), each mapped back and averaged. Noul = options "true"/"false" (as the
    letter baseline). Inputs above max_length tokens -> Unsupported (never truncated)."""

    USER = ("Read the input and answer the question by choosing exactly one of the options.\n\n"
            "INPUT:\n{state}\n\nQUESTION:\n{ins}\n\nOPTIONS:\n{options}\n\n"
            "Reply with the letter of the single best option and nothing else.")

    def __init__(self, model="google/gemma-3-1b-it", revision=None, device=None, orders=2, max_length=32768,
                 token_budget=32768, batch_size=64, dtype=None, load_model="1", **_):
        import torch
        from transformers import AutoTokenizer
        self.torch, self.dev = torch, _device(device)
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        self.k, self.max_length, self.budget, self.bs = int(orders), int(max_length), int(token_budget), int(batch_size)
        self.ids = []
        for s in SYMBOLS:
            t = self.tok(s, add_special_tokens=False)["input_ids"]
            if len(t) != 1:
                break
            self.ids.append(t[0])
        self.name = f"chat:{model}@k{self.k}"
        self.model = None
        if _flag(load_model):
            from transformers import AutoModelForCausalLM
            dt = getattr(torch, dtype) if dtype else (torch.bfloat16 if self.dev == "cuda" else torch.float32)
            self.model = AutoModelForCausalLM.from_pretrained(model, revision=revision, dtype=dt).to(self.dev).eval()

    def orders(self, n):
        k = min(self.k, n)
        shifts = sorted({round(s * n / k) % n for s in range(k)})
        return [[(i + sh) % n for i in range(n)] for sh in shifts]

    def encode(self, state, q, texts):
        opts = "\n".join(f"{SYMBOLS[i]}) {t}" for i, t in enumerate(texts))
        msg = [{"role": "user", "content": self.USER.format(state=render(state) or "(empty)", ins=render(q.get("instructions")), options=opts)}]
        kw = {"enable_thinking": False} if "enable_thinking" in str(getattr(self.tok, "chat_template", "") or "") else {}
        r = self.tok.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, **kw)
        if hasattr(r, "keys"):
            r = r["input_ids"]
        if r and isinstance(r[0], list):
            r = r[0]
        return list(r)

    def _texts(self, q):
        keys, texts = options_of(q)
        if q["type"] == "noul":
            keys, texts = ["true", "false"], ["true", "false"]
        return keys, texts

    def batch_call(self, reqs):
        torch = self.torch
        jobs, out, bad = [], [dict() for _ in reqs], {}
        for ri, (state, qs) in enumerate(reqs):
            for k, q in qs.items():
                keys, texts = self._texts(q)
                n = len(texts)
                if n > len(self.ids):
                    bad[ri] = Unsupported(f"{n} options > {len(self.ids)} single-token letters"); break
                for order in self.orders(n):
                    ids = self.encode(state, q, [texts[o] for o in order])
                    if len(ids) > self.max_length:
                        bad[ri] = Unsupported(f"prompt of {len(ids)} tokens > {self.max_length}"); break
                    jobs.append((ri, k, q, keys, order, ids))
                if ri in bad:
                    break
        jobs = sorted([j for j in jobs if j[0] not in bad], key=lambda j: len(j[5]))
        acc = {}
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else (self.tok.eos_token_id or 0)
        i = 0
        while i < len(jobs):
            j = i + 1
            while j < len(jobs) and len(jobs[j][5]) * (j - i + 1) <= self.budget and j - i < self.bs:
                j += 1
            ch = jobs[i:j]; L = max(len(c[5]) for c in ch)
            ids = torch.full((len(ch), L), pad, dtype=torch.long); mask = torch.zeros((len(ch), L), dtype=torch.long)
            for r, c in enumerate(ch):
                ids[r, L - len(c[5]):] = torch.tensor(c[5]); mask[r, L - len(c[5]):] = 1
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            with torch.no_grad():
                lg = self.model(input_ids=ids.to(self.dev), attention_mask=mask.to(self.dev), position_ids=pos.to(self.dev),
                                logits_to_keep=1).logits[:, -1].float()
            for r, c in enumerate(ch):
                ri, k, q, keys, order, _ = c
                n = len(order)
                p = lg[r].softmax(-1)[self.ids[:n]].double(); p = (p / p.sum()).tolist()
                a = acc.setdefault((ri, k), [0.0] * n)
                m = len(self.orders(n))
                for slot, o in enumerate(order):
                    a[o] += p[slot] / m
            i = j
        for ri, (state, qs) in enumerate(reqs):
            if ri in bad:
                continue
            for k, q in qs.items():
                keys, _ = self._texts(q)
                a = acc[(ri, k)]
                out[ri][k] = ({"type": "noul", "noul": float(a[0] / sum(a))} if q["type"] == "noul"
                              else answer_from_probs(q, options_of(q)[0], a))
        return [bad.get(ri, out[ri]) for ri in range(len(reqs))]

    def plan(self, state, questions):
        out = {}
        for k, q in questions.items():
            keys, texts = self._texts(q)
            if len(texts) > len(self.ids):
                out[k] = {"tokens": None, "limit": self.max_length, "status": "unsupported", "why": "letters"}; continue
            n = len(self.encode(state, q, texts))
            out[k] = {"tokens": n, "limit": self.max_length, "status": "unsupported" if n > self.max_length else "fit",
                      "orders": len(self.orders(len(texts)))}
        return out
