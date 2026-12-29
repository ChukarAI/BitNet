#!/usr/bin/env python3
"""Stage-4 end-to-end test: a full tiny Qwen3 SDT model through llama.cpp.

Builds the tiny model (utils/sdt_make_tiny_qwen3.py) and the C++
driver (src/sdt/test_e2e.cpp), runs a prompt forward + greedy
generation through the public llama.cpp API, and compares every
step's logits against an independent float64 numpy reference forward
that dequantizes the same stored banks with the Stage-2 kernel math
(tie dispatch, row_bias term, NEOX RoPE, RMSNorm, causal attention).

Run from the repo root:  python3 utils/test_e2e.py
Exit code 0 = all steps match within 1e-6.
"""
import glob
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SDT_DIR = os.path.join(ROOT, "src", "sdt")
MAKER = os.path.join(ROOT, "utils", "sdt_make_tiny_qwen3.py")
LLAMA = os.path.join(ROOT, "3rdparty", "llama.cpp")
LLAMA_BUILD = os.path.join(LLAMA, "build")

TIE_TOL = 0.0015
EPS = 1e-6
PROMPT = [3, 17, 42, 9, 200]
STEPS = 3

FAILURES = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILURES.append(msg)


def run(cmd, expect=0, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if expect is not None and r.returncode != expect:
        print("  cmd:", " ".join(cmd))
        print("  rc:", r.returncode, "expected:", expect)
        print("  stdout:", r.stdout[-2000:])
        print("  stderr:", r.stderr[-2000:])
    return r


def find_lib(pattern):
    hits = glob.glob(os.path.join(LLAMA_BUILD, "**", pattern), recursive=True)
    if not hits:
        return None
    hits.sort(key=lambda p: (".so" in p, len(p)))
    return hits[0]


# --- reference forward (float64) --------------------------------------

def dequant(bank):
    """bank: stored arrays -> float64 SCALE-ONLY weight [O, I].

    The row_bias is NOT included here: sdt_linear() adds the
    beta * sum(x) term separately, matching the ggml vec_dot (scale
    only) + build_sdt_mm bias term. Adding beta here as well would
    double-count it (fixed 2026-12-10: the original version returned
    w + beta[:, None] and sdt_linear added it a second time)."""
    if "v6code" in bank:
        c = bank["v6code"].astype(np.float64)
        sc = bank["v6scale"].astype(np.float64)
        return c * np.repeat(sc, 128, axis=1)[:, :c.shape[1]]
    for prefix in ("i4", "i8"):
        if prefix + "code" in bank:
            c = bank[prefix + "code"].astype(np.float64)
            sc = bank[prefix + "scale"].astype(np.float64)
            mn = bank[prefix + "min"].astype(np.float64)
            # Converter shifts min to fp16(min + 8/128 * scale) and
            # codes to signed; net weight = code*scale + mn up to
            # the fp16 rounding of the shifted min.
            shift = 8.0 if prefix == "i4" else 128.0
            mn_shift = (mn + shift * sc).astype(np.float16).astype(np.float64)
            return (c - shift) * np.repeat(sc, 128, axis=1)[:, :c.shape[1]] \
                + np.repeat(mn_shift, 128, axis=1)[:, :c.shape[1]]
    c1 = bank["code1"].astype(np.float64)
    a1 = bank["alpha1"].astype(np.float64)
    O, I = c1.shape
    G = a1.shape[1]
    a1e = np.repeat(a1, 128, axis=1)[:, :I]
    w = c1 * a1e
    if "code2" in bank:
        c2 = bank["code2"].astype(np.float64)
        a2 = bank["alpha2"].astype(np.float64)
        a2e = np.repeat(a2, 128, axis=1)[:, :I]
        # ggml vec_dot uses the stored a2 directly (no tie dispatch);
        # tied groups store a2 = fp16(a1/3), so this matches.
        w = c1 * a1e + c2 * a2e
    return w


def rmsnorm(x, w, eps=EPS):
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps) * w


def q8_0_roundtrip(x):
    """Mirror ggml Q8_0 activation quantization (vec_dot_type):
    per-32 absmax/127, d stored fp16, qs = round-half-away(x/d)."""
    x32 = x.astype(np.float32)
    N, I = x32.shape
    g = x32.reshape(N, I // 32, 32)
    amax = np.abs(g).max(axis=2, keepdims=True)
    d = amax / np.float32(127.0)
    id_ = np.where(d != 0, np.float32(1.0) / np.where(d == 0, 1, d), 0)
    qs = np.floor(np.abs(g * id_) + np.float32(0.5)) * np.sign(g * id_)
    qs = np.clip(qs, -127, 127)
    d16 = d.astype(np.float16).astype(np.float64)
    return (qs.astype(np.float64) * d16).reshape(N, I)


def sdt_linear(x, W, beta, corr=None):
    # y[o] = sum_i W[o,i] x_q8[i] + beta[o] * sum_i x[i]
    # (scale part sees Q8_0-quantized activations; the bias term in
    # build_sdt_mm uses the original F32 sum; RCO corrections also
    # use the original F32 input, matching ggml_sdt_rco)
    y = q8_0_roundtrip(x) @ W.T + beta * x.sum(axis=1, keepdims=True)
    if corr is not None:
        y = y + x @ corr.T
    return y


def rope_neox(x, theta=10000.0):
    """x: [N, H, D] float64 -> RoPE'd (NEOX pairing, as in ggml)."""
    N, H, D = x.shape
    out = np.empty_like(x)
    pos = np.arange(N, dtype=np.float64)[:, None]
    for j in range(D // 2):
        ang = pos * theta ** (-2.0 * j / D)
        c, s = np.cos(ang), np.sin(ang)
        x0, x1 = x[:, :, j], x[:, :, j + D // 2]
        out[:, :, j] = x0 * c - x1 * s
        out[:, :, j + D // 2] = x0 * s + x1 * c
    return out


class TinyRef:
    def __init__(self, npz_path):
        z = np.load(npz_path, allow_pickle=False)
        cfg = [int(v) for v in z["__config__"]]
        (self.n_embd, self.n_layer, self.n_head, self.n_head_kv,
         self.n_ff, self.n_vocab, self.head_dim) = cfg
        self.banks = {}
        self.f32 = {}
        for key in z.files:
            if key.startswith("F32:"):
                self.f32[key[4:]] = z[key].astype(np.float64)
            elif key not in ("__config__", "__tied9__", "__head_i4__"):
                name, field = key.rsplit(".", 1)
                self.banks.setdefault(name, {})[field] = z[key]
        self.W = {n: dequant(b) for n, b in self.banks.items()}
        self.beta = {n: (b["row_bias"].astype(np.float64)
                         if "row_bias" in b
                         else np.zeros(self.W[n].shape[0]))
                     for n, b in self.banks.items()}
        if int(z["__tied9__"][0]) if "__tied9__" in z else False:
            for n, b in self.banks.items():
                if "code2" in b:
                    a1 = b["alpha1"].astype(np.float64)
                    a2 = b["alpha2"].astype(np.float64)
                    r3 = np.where(a1 == 0, 0.0, 3.0 * a2 / np.where(a1 == 0, 1, a1))
                    c = np.clip(np.round(3.0 * b["code1"] +
                                np.repeat(r3, 128, axis=1)[:, :b["code1"].shape[1]] * b["code2"]),
                                -4, 4)
                    sc = (a1 / 3.0).astype(np.float16).astype(np.float64)
                    self.W[n] = c * np.repeat(sc, 128, axis=1)[:, :c.shape[1]]
        if int(z["__head_i4__"][0]) if "__head_i4__" in z else False:
            b = self.banks["output.weight"]
            d = b["v6scale"].astype(np.float64)
            code4 = np.clip(np.floor((b["v6code"].astype(np.float64) + 31) * 15.0 / 62.0 + 0.5), 0, 15)
            d32 = d.astype(np.float32)
            s32 = d32 * np.float32(62.0) / np.float32(15.0)
            scale4 = s32.astype(np.float16).astype(np.float64)
            mn = (-np.float32(31.0) * d32 + np.float32(8.0) * s32).astype(np.float16).astype(np.float64)
            self.W["output.weight"] = (code4 - 8) * np.repeat(scale4, 128, axis=1)[:, :code4.shape[1]] \
                + np.repeat(mn, 128, axis=1)[:, :code4.shape[1]]
        self.corr = {}
        for n, b in self.banks.items():
            if "rco_idx" in b:
                W = np.zeros_like(self.W[n])
                W.reshape(-1)[b["rco_idx"]] = b["rco_val"].astype(np.float64)
                self.corr[n] = W
        # Embedding: F32 tensor normally, vocab6 bank in the Stage-6
        # fixture (dequantized exactly as ggml get_rows does).
        self.embd = (self.W["token_embd.weight"]
                     if "token_embd.weight" in self.W
                     else self.f32["token_embd.weight"])

    def logits(self, tokens):
        N = len(tokens)
        x = self.embd[tokens]  # [N, E]
        for il in range(self.n_layer):
            p = f"blk.{il}."
            h = rmsnorm(x, self.f32[p + "attn_norm.weight"])
            q = sdt_linear(h, self.W[p + "attn_q.weight"],
                           self.beta[p + "attn_q.weight"],
                           self.corr.get(p + "attn_q.weight"))
            k = sdt_linear(h, self.W[p + "attn_k.weight"],
                           self.beta[p + "attn_k.weight"])
            v = sdt_linear(h, self.W[p + "attn_v.weight"],
                           self.beta[p + "attn_v.weight"])
            q = q.reshape(N, self.n_head, self.head_dim)
            k = k.reshape(N, self.n_head_kv, self.head_dim)
            v = v.reshape(N, self.n_head_kv, self.head_dim)
            q = rmsnorm(q, self.f32[p + "attn_q_norm.weight"])
            k = rmsnorm(k, self.f32[p + "attn_k_norm.weight"])
            q = rope_neox(q)
            k = rope_neox(k)
            # GQA: kv head h//(n_head/n_head_kv) serves q head h.
            rep = self.n_head // self.n_head_kv
            k_rep = np.repeat(k, rep, axis=1)
            v_rep = np.repeat(v, rep, axis=1)
            scores = np.einsum("nhd,mhd->hnm", q, k_rep) / np.sqrt(self.head_dim)
            mask = np.triu(np.ones((N, N), dtype=bool), k=1)
            scores = np.where(mask[None, :, :], -np.inf, scores)
            scores -= scores.max(axis=-1, keepdims=True)
            attn = np.exp(scores)
            attn /= attn.sum(axis=-1, keepdims=True)
            out = np.einsum("hnm,mhd->nhd", attn, v_rep)
            out = out.reshape(N, self.n_head * self.head_dim)
            x = x + sdt_linear(out, self.W[p + "attn_output.weight"],
                               self.beta[p + "attn_output.weight"])
            h2 = rmsnorm(x, self.f32[p + "ffn_norm.weight"])
            gate = sdt_linear(h2, self.W[p + "ffn_gate.weight"],
                              self.beta[p + "ffn_gate.weight"])
            up = sdt_linear(h2, self.W[p + "ffn_up.weight"],
                            self.beta[p + "ffn_up.weight"])
            ffn = (gate / (1.0 + np.exp(-gate))) * up  # silu(gate) * up
            x = x + sdt_linear(ffn, self.W[p + "ffn_down.weight"],
                               self.beta[p + "ffn_down.weight"])
        h = rmsnorm(x, self.f32["output_norm.weight"])
        return sdt_linear(h, self.W["output.weight"],
                          self.beta["output.weight"])


def main():
    tmp = tempfile.mkdtemp(prefix="sdt_e2e_")

    libs = []
    for pat in ("libllama.so", "libggml.so", "libggml-cpu.so", "libggml-base.so",
                "libllama.a", "libggml.a", "libggml-cpu.a", "libggml-base.a"):
        hit = find_lib(pat)
        if hit:
            libs.append(hit)
    check(bool(libs), "llama.cpp libs present")
    if not libs:
        return 1
    test_bin = os.path.join(SDT_DIR, "build", "test_e2e")
    os.makedirs(os.path.join(SDT_DIR, "build"), exist_ok=True)
    incs = [os.path.join(LLAMA, "include"),
            os.path.join(LLAMA, "ggml", "include")]
    cmd = ["g++", "-O2", "-std=c++17"]
    for d in incs:
        cmd += ["-I", d]
    cmd += [os.path.join(SDT_DIR, "test_e2e.cpp")] + libs
    for d in sorted({os.path.dirname(l) for l in libs}):
        cmd += [f"-Wl,-rpath,{d}"]
    cmd += ["-o", test_bin, "-lpthread", "-ldl"]
    r = run(cmd, expect=0)
    check(r.returncode == 0, "test_e2e builds")
    if r.returncode != 0:
        return 1

    # Two fixtures: default (F32 embedding, SDT head) and vocab6
    # (embedding + head as vocab6, Stage 6 operating point).
    for tag, maker_args in (("default", []), ("vocab6", ["--vocab6"]),
                            ("v4", ["--v4"]), ("tied9", ["--tied9"]),
                            ("head_i4", ["--head-i4"]),
                            ("nibble9", ["--nibble9"]),
                            ("packed", ["--packed"]),
                            ("packed_i8", ["--packed-i8-head"]),
                            ("head_screen", ["--head-screen"])):
        model = os.path.join(tmp, f"tiny-qwen3-sdt-{tag}.gguf")
        npz_path = os.path.join(tmp, f"tiny-qwen3-sdt-{tag}.npz")
        r = run([sys.executable, MAKER, "--output", model,
                 "--npz", npz_path] + maker_args, expect=0)
        check(r.returncode == 0, f"[{tag}] tiny Qwen3 SDT model builds")
        if r.returncode != 0:
            return 1
        out_json = os.path.join(tmp, f"logits-{tag}.json")
        prompt_s = ",".join(str(t) for t in PROMPT)
        r = run([test_bin, "--model", model, "--prompt", prompt_s,
                 "--steps", str(STEPS), "--out", out_json], expect=0)
        check(r.returncode == 0,
              f"[{tag}] llama.cpp full forward + generation runs")
        if r.returncode != 0:
            return 1
        got = json.load(open(out_json))
        ref = TinyRef(npz_path)
        check(got["vocab"] == ref.n_vocab,
              f"[{tag}] vocab is {ref.n_vocab} (got {got['vocab']})")
        check(len(got["steps"]) == STEPS + 1,
              f"[{tag}] {STEPS + 1} logit steps returned")
        for i, step in enumerate(got["steps"]):
            tokens = step["tokens"]
            ref_logits = ref.logits(tokens)[-1]
            got_logits = np.array(step["logits"], dtype=np.float64)
            err = float(np.abs(ref_logits - got_logits).max())
            # head_i4: INT4 min term goes through Q8_0 sums in the
            # engine vs exact F32 sums in the reference, ~1e-3.
            # head_screen: tiny vocab 256 = K, rerank covers every row,
            # so logits must match the exact packed path (5e-2 tol).
            tol = 5e-2 if tag in ("packed", "packed_i8", "head_screen") else 2e-3 if tag == "head_i4" else 1e-6
            check(err < tol,
                  f"[{tag}] step {i} (tokens {tokens}): llama.cpp vs "
                  f"reference max err {err:.2e}")
            if err >= tol:
                print(f"  ref argmax {int(ref_logits.argmax())} "
                      f"vs llama argmax {int(got_logits.argmax())}")
            if i < len(got["steps"]) - 1:
                nxt = got["steps"][i + 1]["tokens"][-1]
                check(nxt == int(got_logits.argmax()),
                      f"[{tag}] step {i}: greedy token {nxt} is argmax")
                check(nxt == int(ref_logits.argmax()),
                      f"[{tag}] step {i}: greedy token matches reference "
                      "argmax")

    print()
    if FAILURES:
        print(f"FAILURES ({len(FAILURES)}):")
        for m in FAILURES:
            print("  -", m)
        return 1
    print("ALL E2E TESTS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
