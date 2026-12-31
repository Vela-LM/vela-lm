"""Xuất HTML: top token ứng viên và attention của từng bước sinh."""

import argparse
import html
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

from data.encoder import Encoder
from inference.generate import generate
from scripts.ask import load_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize a model's generation.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument(
        "--tokenizer", type=str, default="tokenizer/artifacts/vocab-vi.json"
    )
    parser.add_argument("--question", type=str, required=True)
    parser.add_argument("--penalty", type=float, default=1.5)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=60)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--top-alts", type=int, default=5)
    parser.add_argument("--out", type=str, default="reports/thinking.html")
    return parser.parse_args()


class AttentionProbe:
    # SDPA không trả attention weights nên tính lại QK^T từ input của từng layer

    def __init__(self, model):
        self.model = model
        self.inputs = {}
        self.handles = []

    def __enter__(self):
        for i, block in enumerate(self.model.blocks):
            self.handles.append(
                block.attn.register_forward_pre_hook(self._make_hook(i))
            )
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()

    def _make_hook(self, layer_idx):
        def hook(_module, args):
            self.inputs[layer_idx] = args[0].detach()
        return hook

    def weights_for_last_position(self):
        out = []
        for layer_idx, block in enumerate(self.model.blocks):
            attn = block.attn
            x = self.inputs[layer_idx]
            B, T, _ = x.shape
            qkv = attn.qkv_proj(x)
            q, k, _ = qkv.split(attn.d_model, dim=-1)

            def split_heads(t):
                return t.view(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)

            q, k = split_heads(q), split_heads(k)
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(attn.head_dim)
            causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            scores = scores.masked_fill(~causal, float("-inf"))
            weights = F.softmax(scores, dim=-1)
            out.append(weights[0, :, -1, :].cpu())
        return out


def generate_traced(model, encoder, probe, args, device):
    vocab = encoder.vocab
    ids = torch.tensor([encoder.encode_chat(args.question)], device=device)
    steps = []

    def record(trace):
        # on_step chạy ngay sau forward của bước này nên probe vẫn giữ đúng input
        token_id = int(trace["token_ids"][0, 0])
        steps.append(
            {
                "chosen_id": token_id,
                "chosen_token": vocab.decode_id(token_id),
                "chosen_prob": float(trace["probabilities_selected"][0, 0]),
                "candidates": [
                    {"token": vocab.decode_id(int(i)), "prob": float(p)}
                    for i, p in zip(trace["top_token_ids"][0].tolist(), trace["top_probabilities"][0].tolist())
                ],
                "ctxTokens": [vocab.decode_id(int(i)) for i in trace["context_ids"][0]],
                "attn": [w.tolist() for w in probe.weights_for_last_position()],
            }
        )

    out = generate(
        model,
        ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        do_sample=not args.greedy,
        repetition_penalty=args.penalty,
        eos_token_id=vocab.eos_id,
        pad_token_id=vocab.pad_id,
        on_step=record,
        trace_top_n=args.top_alts,
    )
    return out[0].tolist(), ids.shape[1], steps


def build_html(question, prompt_ids, answer_ids, steps, encoder, args, model_cfg):
    vocab = encoder.vocab
    data = {
        "question": question,
        "promptTokens": [vocab.decode_id(i) for i in prompt_ids],
        "steps": steps,
        "nLayers": model_cfg["n_layers"],
        "nHeads": model_cfg["n_heads"],
        "greedy": bool(args.greedy or args.temperature <= 0.0),
    }
    answer = encoder.decode(answer_ids)

    cfg_line = (
        f"layers={model_cfg['n_layers']}  heads={model_cfg['n_heads']}  "
        f"d_model={model_cfg['d_model']}  vocab={model_cfg['vocab_size']}  "
        f"decoding={'greedy' if data['greedy'] else 'sampled'}  "
        f"penalty={args.penalty}  top_k={args.top_k}  top_p={args.top_p}  "
        f"T={args.temperature}"
    )

    template = HTML_TEMPLATE
    return (
        template
        .replace("__QUESTION__", html.escape(question))
        .replace("__ANSWER__", html.escape(answer or "(empty)"))
        .replace("__CFG__", html.escape(cfg_line))
        .replace("__DATA__", json.dumps(data, ensure_ascii=False))
    )


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    encoder = Encoder.from_file(args.tokenizer)
    model = load_model(args.checkpoint, device)

    cfg_path = os.path.join(os.path.dirname(args.checkpoint), "model_config.json")
    with open(cfg_path, encoding="utf-8") as f:
        model_cfg = json.load(f)

    print(f"[viz] {args.checkpoint}  device={device}")
    print(f"[viz] Q: {args.question}")

    with AttentionProbe(model) as probe:
        with torch.inference_mode():
            full_ids, prompt_len, steps = generate_traced(
                model, encoder, probe, args, device
            )

    prompt_ids, answer_ids = full_ids[:prompt_len], full_ids[prompt_len:]
    print("[viz] A:", encoder.decode(answer_ids))

    report = build_html(args.question, prompt_ids, answer_ids, steps, encoder, args, model_cfg)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"[viz] wrote {args.out}  ({len(steps)} steps)")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>VelaLM - thinking trace</title>
<style>
  :root { color-scheme: dark; }
  body { font-family: ui-monospace, "Cascadia Code", Menlo, Consolas, monospace;
         background:#0d1117; color:#c9d1d9; margin:0; padding:24px; }
  h1 { font-size:18px; font-weight:600; }
  .meta { color:#8b949e; font-size:12px; margin-bottom:18px; }
  .box { background:#161b22; border:1px solid #30363d; border-radius:8px;
         padding:14px 16px; margin-bottom:18px; }
  .q { color:#58a6ff; }
  .a { color:#7ee787; }
  .label { font-size:11px; text-transform:uppercase; letter-spacing:.08em;
           color:#8b949e; margin-bottom:6px; }
  .prompt .tok { display:inline-block; padding:2px 6px; margin:2px; border-radius:5px;
                 background:#1f2937; border:1px solid #374151; }
  .step { border-left:2px solid #30363d; padding-left:12px; margin:14px 0; }
  .step .head { font-size:13px; }
  .chosen { color:#7ee787; font-weight:600; }
  .cands { display:flex; gap:6px; flex-wrap:wrap; margin:6px 0; }
  .cand { background:#21262d; border:1px solid #30363d; border-radius:5px;
          padding:2px 8px; font-size:12px; }
  .cand .bar { display:inline-block; height:6px; background:#58a6ff;
               border-radius:3px; vertical-align:middle; margin-right:6px; }
  .cand.top { border-color:#7ee787; }
  table.heat { border-collapse:collapse; margin-top:6px; }
  table.heat td { padding:0; }
  .cell { display:inline-block; height:22px; line-height:22px; text-align:center;
          font-size:10px; border:1px solid #0d1117; white-space:nowrap; }
  .rowlbl { color:#8b949e; font-size:10px; padding-right:6px; text-align:right; }
  select { background:#161b22; color:#c9d1d9; border:1px solid #30363d;
           border-radius:5px; padding:4px 8px; }
  details summary { cursor:pointer; color:#8b949e; font-size:12px; }
</style>
</head>
<body>
<h1>VelaLM - how it thinks</h1>
<div class="meta" id="cfg">__CFG__</div>

<div class="box">
  <div class="label">Question</div>
  <div class="q">__QUESTION__</div>
</div>
<div class="box">
  <div class="label">Answer (generated)</div>
  <div class="a">__ANSWER__</div>
</div>

<div class="box">
  <div class="label">Prompt tokens (the context the model attends to)</div>
  <div class="prompt" id="prompt"></div>
  <div style="margin-top:10px">
    <span class="label">Attention view:</span>
    <select id="view" onchange="renderAll()">
      <option value="avghead">average over heads</option>
    </select>
    <select id="layer" onchange="renderAll()"></select>
    <span class="meta">darker = the deciding position looks at that token more</span>
  </div>
</div>

<div id="steps"></div>

<script>
const DATA = __DATA__;

function esc(s){return (s||"").replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));}
function disp(t){return (t||"").replaceAll("▁","·");}

function colorFor(w, max){
  const a = max>0 ? w/max : 0;
  // blue ramp
  const r = Math.round(20 + a*70);
  const g = Math.round(30 + a*120);
  const b = Math.round(60 + a*195);
  const fg = a>0.6 ? "#0d1117" : "#c9d1d9";
  return {bg:`rgb(${r},${g},${b})`, fg, a};
}

function setupControls(){
  const vsel = document.getElementById("view");
  for(let h=0;h<DATA.nHeads;h++){
    const o=document.createElement("option");
    o.value="head"+h; o.textContent="head "+h; vsel.appendChild(o);
  }
  const lsel = document.getElementById("layer");
  for(let l=0;l<DATA.nLayers;l++){
    const o=document.createElement("option");
    o.value=l; o.textContent="layer "+l; lsel.appendChild(o);
  }
  // default: a mid layer
  lsel.value = Math.floor(DATA.nLayers/2);
}

function headMatrix(step, layerIdx, view){
  const layer = step.attn[layerIdx]; // (n_heads, ctx)
  if(view==="avghead"){
    const ctx = layer[0].length;
    const out = new Array(ctx).fill(0);
    for(let j=0;j<ctx;j++){ let s=0; for(const h of layer) s+=h[j]; out[j]=s/layer.length; }
    return out;
  }
  const h = parseInt(view.replace("head",""));
  return layer[h];
}

function heatRow(step){
  const view = document.getElementById("view").value;
  const layer = parseInt(document.getElementById("layer").value);
  const vals = headMatrix(step, layer, view);
  const max = Math.max(...vals, 1e-9);
  let cells = "";
  for(let j=0;j<vals.length;j++){
    const {bg,fg,a} = colorFor(vals[j], max);
    const tok = step.ctxTokens[j] || "";
    const lbl = disp(tok);
    cells += `<td><span class="cell" style="background:${bg};color:${fg};opacity:${0.35+a*0.65}" title="${esc(lbl)}: ${vals[j].toFixed(3)}">${a>0.5?"&#9608;":""}</span></td>`;
  }
  return `<table class="heat"><tr><td class="rowlbl">L${layer}</td>${cells}</tr></table>`;
}

function renderAll(){
  const root = document.getElementById("steps");
  let html = "";
  DATA.steps.forEach((step,i)=>{
    const cands = step.candidates.map((c,ci)=>{
      const pct = (c.prob*100).toFixed(1);
      const w = Math.round(Math.min(c.prob,1)*90)+4;
      return `<span class="cand${ci===0?" top":""}"><span class="bar" style="width:${w}px"></span>${esc(disp(c.token))} ${pct}%</span>`;
    }).join("");
    html += `<div class="step">
      <div class="head">step ${i} &rarr; <span class="chosen">${esc(disp(step.chosen_token))}</span></div>
      <div class="label" style="margin-top:6px">considered next tokens</div>
      <div class="cands">${cands}</div>
      <details><summary>attention onto prompt at this step</summary>${heatRow(step)}</details>
    </div>`;
  });
  root.innerHTML = html;
}

function renderPrompt(){
  const p = document.getElementById("prompt");
  p.innerHTML = DATA.promptTokens.map(t=>`<span class="tok">${esc(disp(t))}</span>`).join("");
}

setupControls();
renderPrompt();
renderAll();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
