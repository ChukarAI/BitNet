#!/usr/bin/env python3
"""Tiny Tucy graph fixture + independent numpy reference logits.

Writes <out>.sdt (all tensors rest_int8 / raw bf16, loader stage 1)
and <out>.expected.json with decode (20 single steps, loops=2,
exercises HKV16 cold archive past the 16 hot window) and prefill
(5-token chunk, fresh cache) logits from a numpy implementation of
impl/tucy_chat/model.py math. Small dims:
hidden 64, vocab 128, intermediate 128, layers 2 input + 3 recurrent
+ 2 output, types [gdp, attn, gdp, mlp, attn, mlp, gdp],
attn 4q/2kv head_dim 16, GDP hv8 dv8 hk2 dk16 m3 conv4,
cond hidden 16, adapter rank 16.
"""
import hashlib, json, math, random, struct, sys
import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from make_tucy_fixture import rans_encode, fp16

H, VOCAB, INTER = 64, 128, 128
TYPES = ["linear_attention", "full_attention", "linear_attention",
         "mlp", "full_attention", "mlp", "linear_attention"]
N_IN, N_REC, N_OUT = 2, 3, 2
QH, KVH, HD = 4, 2, 16
HV, DV, HK, DK, M, CONV = 8, 8, 2, 16, 3, 4
VD, KD = HV * DV, HK * DK
CONV_DIM = M * VD + M * KD + KD
COND, RANK, EPS = 16, 16, 1e-5
rng = random.Random(20261229)
W = {}          # name -> np float64 array (dequantized values)
entries, rest, payload = [], [], bytearray()


def add_int8(name, shape, scale=0.004, mn=-0.5, center=128, spread=60):
    n = int(np.prod(shape))
    codes = [max(0, min(255, center + rng.randint(-spread, spread)))
             for _ in range(n)]
    gp = [[mn, scale]] * (n // 128 + (1 if n % 128 else 0))
    # loader: matrix n%128==0 -> I8 canonical; 1D -> fp32 exact form.
    # Both dequantize to mn + code*scale up to fp16 shift rounding in
    # the I8 path: scale*(code-128)+fp16(mn+128*scale).
    if len(shape) >= 2 and n % 128 == 0:
        vals = [fp16(scale) * (c - 128) + fp16(fp16(mn) + 128 * fp16(scale))
                for c in codes]
    else:
        vals = [fp16(mn) + c * fp16(scale) for c in codes]
    freq, enc = rans_encode(codes, 256)
    gp_b = np.array(gp, dtype=np.float16).tobytes()
    rest.append({"name": name, "scheme": "rest_int8", "shape": shape,
                 "alpha": 256, "freq": freq,
                 "rans_offset": len(payload), "rans_len": len(enc),
                 "gp_offset": len(payload) + len(enc), "gp_len": len(gp_b),
                 "codes_sha256": hashlib.sha256(bytes(codes)).hexdigest()})
    payload.extend(enc); payload.extend(gp_b)
    W[name] = np.array(vals, dtype=np.float64).reshape(shape)


def add_raw(name, shape, lo=0.8, hi=1.2):
    vals = [rng.uniform(lo, hi) for _ in range(int(np.prod(shape)))]
    bf = (np.array(vals, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
    raw_b = bf.tobytes()
    rest.append({"name": name, "shape": shape, "dtype": "torch.bfloat16",
                 "scheme": "raw", "offset": len(payload), "len": len(raw_b),
                 "sha256": hashlib.sha256(raw_b).hexdigest()})
    payload.extend(raw_b)
    W[name] = (bf.astype(np.uint32) << 16).view(np.float32).astype(np.float64).reshape(shape)


def lin(name, out, inp, **kw):
    add_int8(name + ".weight", [out, inp], **kw)


# vocab
add_int8("model.embed_tokens.weight", [VOCAB, H], scale=0.004)
add_int8("lm_head.weight", [VOCAB, H], scale=0.004)
for i, t in enumerate(TYPES):
    p = f"model.layers.{i}."
    add_raw(p + "norm.weight", [H])
    if t == "mlp":
        lin(p + "mixer.up_proj", INTER, H)
        lin(p + "mixer.down_proj", H, INTER)
    elif t == "full_attention":
        lin(p + "mixer.q_proj", QH * HD, H)
        lin(p + "mixer.k_proj", KVH * HD, H)
        lin(p + "mixer.v_proj", KVH * HD, H)
        lin(p + "mixer.o_proj", H, QH * HD)
    else:
        lin(p + "mixer.q_proj", KD, H)
        lin(p + "mixer.k_proj", M * KD, H)
        lin(p + "mixer.v_proj", M * VD, H)
        lin(p + "mixer.z_proj", VD, H)
        lin(p + "mixer.out_proj", H, VD)
        lin(p + "mixer.a_proj", HV, H)
        lin(p + "mixer.b_proj", M * HV, H)
        add_int8(p + "mixer.conv1d.weight", [CONV_DIM, 1, CONV],
                 scale=0.002, mn=-0.25)
        add_int8(p + "mixer.A_log", [HV], scale=0.002, mn=-0.25, center=140, spread=20)
        add_int8(p + "mixer.dt_bias", [HV], scale=0.002, mn=-0.25, center=180, spread=20)
        add_raw(p + "mixer.norm.weight", [VD])
    if i >= N_IN:
        c = p + "loop_conditioning."
        for head, out in [("gamma_head", H), ("beta_head", H),
                          ("gate_head", H), ("adapter_gate", RANK)]:
            lin(c + head, out, COND, scale=0.004)
            add_int8(c + head + ".bias", [out], scale=0.001, mn=-0.125)
        lin(c + "down_proj", RANK, H)
        lin(c + "up_proj", H, RANK)
lin("model.loop_conditioner.mlp.0", COND, 2 * COND)
add_int8("model.loop_conditioner.mlp.0.bias", [COND], scale=0.001, mn=-0.125)
lin("model.loop_conditioner.mlp.2", COND, COND)
add_int8("model.loop_conditioner.mlp.2.bias", [COND], scale=0.001, mn=-0.125)
for head in ["entry_gamma", "entry_beta", "input_mix", "exit_gate"]:
    lin("model.loop_seam." + head, H, COND)
    add_int8("model.loop_seam." + head + ".bias", [H], scale=0.001, mn=-0.125)
add_raw("model.loop_seam.entry_norm.weight", [H])
lin("model.state_update.proj", H, H)
add_int8("model.state_update.proj.bias", [H], scale=0.001, mn=-0.125)
add_int8("model.state_update.base_alpha_raw", [H], scale=0.001, mn=-0.125, center=160, spread=30)
add_raw("model.norm_f.weight", [H])

# ---- numpy reference (model.py math, float64) ----
def rms(x, w=None):
    y = x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + EPS)
    return y if w is None else y * w

def silu(x): return x / (1 + np.exp(-x))
def sigmoid(x): return 1 / (1 + np.exp(-x))
def softplus(x): return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)

def conditioner(progress, budget):
    half = COND // 2
    def embed(v):
        j = np.arange(half)
        freqs = np.exp(-math.log(100.0) * j / half)
        args = v * freqs * 100.0
        return np.concatenate([np.cos(args), np.sin(args)])
    x = np.concatenate([embed(progress), embed(budget)])
    h = silu(W["model.loop_conditioner.mlp.0.weight"] @ x
             + W["model.loop_conditioner.mlp.0.bias"])
    return W["model.loop_conditioner.mlp.2.weight"] @ h \
        + W["model.loop_conditioner.mlp.2.bias"]

class Cache:
    def __init__(self):
        self.attn = {}   # (layer,loop) -> (K list, V list) HKV16-simulated
        self.gdp = {}

def bf16(x):
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)

def hkv_archive(kv):
    """kv: list of (k,v) arrays [KVH,HD] already bf16-rounded.
    Return materialized list with positions older than hot 16
    replaced by int8-archive dequantized values (hkv16 semantics,
    applied incrementally: archive happens on append overflow, so
    a position is quantized once from its bf16 value)."""
    return kv  # handled incrementally in attn_forward

def attn_forward(i, loop, h, cache):
    p = f"model.layers.{i}.mixer."
    seq = h.shape[0]
    q = (h @ W[p + "q_proj.weight"].T).reshape(seq, QH, HD)
    k = (h @ W[p + "k_proj.weight"].T).reshape(seq, KVH, HD)
    v = (h @ W[p + "v_proj.weight"].T).reshape(seq, KVH, HD)
    key = (i, loop)
    past_k, past_v = cache.attn.get(key, ([], []))
    out = np.zeros((seq, QH, HD))
    for s in range(seq):
        for head in range(QH):
            kh = head // (QH // KVH)
            ks = [past_k[t][kh] for t in range(len(past_k))] + \
                 [k[t, kh] for t in range(s + 1)]
            vs = [past_v[t][kh] for t in range(len(past_v))] + \
                 [v[t, kh] for t in range(s + 1)]
            scores = np.array([q[s, head] @ kk for kk in ks]) / math.sqrt(HD)
            wts = np.exp(scores - scores.max()); wts /= wts.sum()
            out[s, head] = sum(w * vv for w, vv in zip(wts, vs))
    # append bf16, archive overflow to int8 (fp16 scale)
    new_k = past_k + [bf16(k[s]) for s in range(seq)]
    new_v = past_v + [bf16(v[s]) for s in range(seq)]
    excess = len(new_k) - 16
    if excess > 0:
        def quant(vecs):
            res = []
            for vec in vecs:
                qv = np.zeros_like(vec)
                for head in range(KVH):
                    scale = max(np.abs(vec[head]).max() / 127.0, 1e-12)
                    s16 = float(np.float16(scale))
                    if s16 < 6e-8: s16 = float(np.float16(6e-8))
                    codes = np.clip(np.rint(vec[head] / s16), -127, 127)
                    qv[head] = codes * s16
                res.append(qv)
            return res
        new_k = quant(new_k[:excess]) + new_k[excess:]
        new_v = quant(new_v[:excess]) + new_v[excess:]
    cache.attn[key] = (new_k, new_v)
    return out.reshape(seq, QH * HD) @ W[p + "o_proj.weight"].T

def gdp_forward(i, loop, h, cache):
    p = f"model.layers.{i}.mixer."
    seq = h.shape[0]
    mixed = np.concatenate([h @ W[p + "v_proj.weight"].T,
                            h @ W[p + "k_proj.weight"].T,
                            h @ W[p + "q_proj.weight"].T], axis=-1)
    keep = CONV - 1
    conv_state, state = cache.gdp.get((i, loop),
        (np.zeros((keep, CONV_DIM)), np.zeros((HV, DV, DK))))
    conv_in = np.concatenate([conv_state, mixed], axis=0)
    cache_conv = conv_in[-keep:]
    cw = W[p + "conv1d.weight"][:, 0, :]          # [conv_dim, K]
    conv = np.stack([silu(sum(cw[:, j] * conv_in[s + j] for j in range(CONV)))
                     for s in range(seq)])
    v = conv[:, :M * VD].reshape(seq, M, HV, DV)
    k = conv[:, M * VD:M * VD + M * KD].reshape(seq, M, HK, DK)
    q = conv[:, M * VD + M * KD:].reshape(seq, HK, DK)
    k = k / np.sqrt(np.sum(k ** 2, axis=-1, keepdims=True) + 1e-6)
    q = q / np.sqrt(np.sum(q ** 2, axis=-1, keepdims=True) + 1e-6) / math.sqrt(DK)
    rep = HV // HK
    k = np.repeat(k, rep, axis=2); q = np.repeat(q, rep, axis=1)
    a = h @ W[p + "a_proj.weight"].T
    decay = np.exp(-np.exp(np.minimum(W[p + "A_log"], 80.0))
                   * softplus(a + W[p + "dt_bias"]))
    beta = sigmoid(h @ W[p + "b_proj.weight"].T).reshape(seq, M, HV)
    outs = []
    for s in range(seq):
        state = state * decay[s][:, None, None]
        for step in range(M):
            kt, vt = k[s, step], v[s, step]
            pred = np.einsum("hvk,hk->hv", state, kt)
            delta = beta[s, step][:, None] * (vt - pred)
            state = state + np.einsum("hv,hk->hvk", delta, kt)
        outs.append(np.einsum("hvk,hk->hv", state, q[s]).reshape(VD))
    cache.gdp[(i, loop)] = (cache_conv, state)
    out = np.stack(outs)
    y = out * silu(h @ W[p + "z_proj.weight"].T)
    y = rms(y.reshape(seq, HK, VD // HK)).reshape(seq, VD) * W[p + "norm.weight"]
    return y @ W[p + "out_proj.weight"].T

def run_layer(i, loop, x, cond, cache):
    p = f"model.layers.{i}."
    h = rms(x, W[p + "norm.weight"])
    branch_gate = None
    if cond is not None:
        c = p + "loop_conditioning."
        scale = 1 + W[c + "gamma_head.weight"] @ cond + W[c + "gamma_head.bias"]
        shift = W[c + "beta_head.weight"] @ cond + W[c + "beta_head.bias"]
        agate = W[c + "adapter_gate.weight"] @ cond + W[c + "adapter_gate.bias"]
        branch_gate = 1 + W[c + "gate_head.weight"] @ cond + W[c + "gate_head.bias"]
        h = scale * h + shift
        h = h + (agate * (h @ W[c + "down_proj.weight"].T)) @ W[c + "up_proj.weight"].T
    t = TYPES[i]
    if t == "mlp":
        y = np.maximum(h @ W[p + "mixer.up_proj.weight"].T, 0) ** 2 \
            @ W[p + "mixer.down_proj.weight"].T
    elif t == "full_attention":
        y = attn_forward(i, loop, h, cache)
    else:
        y = gdp_forward(i, loop, h, cache)
    if branch_gate is not None:
        y = y * branch_gate
    return x + y

def forward(tokens, loops, cache):
    h = W["model.embed_tokens.weight"][tokens]
    for i in range(N_IN):
        h = run_layer(i, 0, h, None, cache)
    input_h = state = h
    budget = min(loops, 4) / 4
    conds = [conditioner((t + 1) / loops, budget) for t in range(loops)]
    for loop in range(loops):
        loop_input = state + input_h
        def seam(name):
            return W[f"model.loop_seam.{name}.weight"] @ conds[loop] \
                + W[f"model.loop_seam.{name}.bias"]
        x = loop_input
        if loop > 0:
            x = (1 + seam("entry_gamma")) * rms(loop_input, W["model.loop_seam.entry_norm.weight"]) \
                + seam("entry_beta") + seam("input_mix") * input_h
        for i in range(N_IN, N_IN + N_REC):
            x = run_layer(i, loop, x, conds[loop], cache)
        beta = sigmoid(loop_input @ W["model.state_update.proj.weight"].T
                       + W["model.state_update.proj.bias"]) \
            * softplus(W["model.state_update.base_alpha_raw"])
        proposal = state + beta * (x - state)
        gate = (1.0 if loop == 0 else 0.0) + seam("exit_gate")
        state = state + gate * (proposal - state)
    h = state
    for i in range(N_IN + N_REC, N_IN + N_REC + N_OUT):
        h = run_layer(i, loops - 1, h, conds[-1], cache)
    hidden = rms(h, W["model.norm_f.weight"])
    return hidden @ W["lm_head.weight"].T

tokens = [3, 17, 42, 5, 99, 12, 7, 64, 1, 30, 55, 8, 21, 77, 2, 44,
          90, 13, 26, 60]
cache = Cache()
decode = [forward([t], 2, cache)[0].tolist() for t in tokens]
prefill = forward(tokens[:5], 2, Cache()).tolist()

out_path = sys.argv[1]
manifest = {"format": "tucy-elastic-rest-rans-v3",
            "params": int(sum(v.size for v in W.values())),
            "group": 128, "entries": entries, "rest": rest}
mb = json.dumps(manifest).encode()
with open(out_path, "wb") as f:
    f.write(b"TUCYSDT1"); f.write(struct.pack("<Q", len(mb)))
    f.write(mb); f.write(payload)
with open(out_path + ".expected.json", "w") as f:
    json.dump({"tokens": tokens, "decode_logits": decode,
               "prefill_logits": prefill}, f)
print("fixture", out_path, "tensors", len(rest),
      "decode[0][:3]", decode[0][:3])
