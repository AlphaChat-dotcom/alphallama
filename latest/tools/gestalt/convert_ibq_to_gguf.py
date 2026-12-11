#!/usr/bin/env python3
# Convert the IBQ-16384 tokenizer's DECODER (TencentARC/IBQ-Tokenizer-16384 imagenet256_16384.ckpt, Apache-2.0) to a GGUF
# for ibq_decode (ggml). Uses the EMA weights, exactly as the reference codec (IBQCodec, ema=True) does: every parameter
# p is read from state_dict["model_ema." + p.replace(".", "")]; the codebook comes from quantize.embedding.weight.
# Only what decoding needs is written: embedding, post_quant_conv, decoder.*. Tensors keep their PyTorch names (dotted)
# and shapes; ggml reads them in reversed dimension order (conv weight [out,in,kh,kw] -> ne [kw,kh,in,out]).
#   convert_ibq_to_gguf.py CKPT OUT.gguf [--f16]      (needs torch, numpy and the llama.cpp tree's gguf-py on PYTHONPATH)
import argparse, hashlib, sys
import numpy as np, torch
import gguf

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("out")
ap.add_argument("--f16", action="store_true", help="store conv / linear weights as F16 (default F32, for exactness)")
a = ap.parse_args()

sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["state_dict"]
# the decoder's parameter names, from the same constructor arguments the reference uses
DD = dict(ch=128, out_ch=3, ch_mult=[1, 1, 2, 2, 4], num_res_blocks=4, attn_resolutions=[16], z_channels=256,
          resolution=256, in_channels=3)
names = []
nl = len(DD["ch_mult"])
def rb(prefix, cin, cout):
    ps = [f"{prefix}.norm1.weight", f"{prefix}.norm1.bias", f"{prefix}.conv1.weight", f"{prefix}.conv1.bias",
          f"{prefix}.norm2.weight", f"{prefix}.norm2.bias", f"{prefix}.conv2.weight", f"{prefix}.conv2.bias"]
    if cin != cout: ps += [f"{prefix}.nin_shortcut.weight", f"{prefix}.nin_shortcut.bias"]
    return ps
def at(prefix):
    return [f"{prefix}.{m}.{t}" for m in ("norm", "q", "k", "v", "proj_out") for t in ("weight", "bias")]
block_in = DD["ch"] * DD["ch_mult"][-1]
curr_res = DD["resolution"] // 2 ** (nl - 1)
names += ["decoder.conv_in.weight", "decoder.conv_in.bias"]
names += rb("decoder.mid.block_1", block_in, block_in) + at("decoder.mid.attn_1") + rb("decoder.mid.block_2", block_in, block_in)
for i in reversed(range(nl)):
    block_out = DD["ch"] * DD["ch_mult"][i]
    for j in range(DD["num_res_blocks"] + 1):
        names += rb(f"decoder.up.{i}.block.{j}", block_in, block_out)
        block_in = block_out
        if curr_res in DD["attn_resolutions"]:
            names += at(f"decoder.up.{i}.attn.{j}")
    if i != 0:
        names += [f"decoder.up.{i}.upsample.conv.weight", f"decoder.up.{i}.upsample.conv.bias"]
        curr_res *= 2
names += ["decoder.norm_out.weight", "decoder.norm_out.bias", "decoder.conv_out.weight", "decoder.conv_out.bias",
          "post_quant_conv.weight", "post_quant_conv.bias", "embedding.weight"]

w = gguf.GGUFWriter(a.out, "ibq")
w.add_string("general.name", "IBQ-Tokenizer-16384 decoder (EMA)")
w.add_string("general.license", "apache-2.0")
w.add_string("ibq.source", "TencentARC/IBQ-Tokenizer-16384 imagenet256_16384.ckpt; network SEED-Voken @c1544efff959")
w.add_string("ibq.ckpt_sha256", hashlib.sha256(open(a.ckpt, "rb").read()).hexdigest())
w.add_uint32("ibq.ch", DD["ch"]); w.add_array("ibq.ch_mult", DD["ch_mult"]); w.add_uint32("ibq.num_res_blocks", DD["num_res_blocks"])
w.add_uint32("ibq.z_channels", DD["z_channels"]); w.add_uint32("ibq.out_ch", DD["out_ch"]); w.add_uint32("ibq.codebook", 16384)
w.add_uint32("ibq.attn_level", nl - 1)   # attention at the lowest-resolution level (attn_resolutions [16] at resolution 256)
w.add_float32("ibq.norm_eps", 1e-6); w.add_uint32("ibq.norm_groups", 32)
n_params = 0
for n in names:
    src = "quantize.embedding.weight" if n == "embedding.weight" else n
    key = "model_ema." + src.replace(".", "")
    if key not in sd:
        sys.exit(f"missing EMA tensor {key} for {n}")
    t = sd[key].detach().float().cpu().numpy()
    if a.f16 and t.ndim >= 2 and n != "embedding.weight":
        t = t.astype(np.float16)
    w.add_tensor(n, np.ascontiguousarray(t))
    n_params += t.size
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print(f"wrote {a.out}: {len(names)} tensors, {n_params / 1e6:.1f}M params, {'F16 weights' if a.f16 else 'F32'}")
