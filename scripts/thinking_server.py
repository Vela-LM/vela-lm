"""Local real-time inference playground using the shared VelaLM decoder."""

import argparse
import json
import math
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from data.encoder import Encoder
from inference.generate import generate
from scripts.ask import load_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve a live VelaLM generation debugger.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default="tokenizer/artifacts/vocab-vi.json")
    parser.add_argument("--penalty", type=float, default=1.5)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


class GenerateRequest(BaseModel):
    question: str
    checkpoint: str | None = None
    tokenizer: str | None = None
    penalty: float | None = Field(None, ge=1.0, le=3.0)
    temperature: float | None = Field(None, ge=0.0, le=2.0)
    top_k: int | None = Field(None, ge=0, le=1000)
    top_p: float | None = Field(None, gt=0.0, le=1.0)
    max_new_tokens: int | None = Field(None, ge=1, le=200)
    greedy: bool = False
    top_n: int = Field(5, ge=1, le=50)
    live_visualization: bool = True
    probability_visualization: bool = True
    debug_metadata: bool = False


def create_app(args: argparse.Namespace) -> FastAPI:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path.cwd().resolve()
    frontend = Path(__file__).with_name("playground")
    checkpoints = available_files(root, "checkpoints", "*.pt", args.checkpoint)
    tokenizers = available_files(root, "tokenizer", "*.json", args.tokenizer)
    models: dict[str, torch.nn.Module] = {}
    encoders: dict[str, Encoder] = {}

    def get_model(path: str):
        if path not in models:
            models[path] = load_model(path, device)
        return models[path]

    def get_encoder(path: str) -> Encoder:
        if path not in encoders:
            encoders[path] = Encoder.from_file(path)
        return encoders[path]

    get_model(args.checkpoint)
    get_encoder(args.tokenizer)
    app = FastAPI(title="VelaLM Live Debugger")
    app.mount("/assets", StaticFiles(directory=frontend), name="assets")

    @app.get("/", response_class=FileResponse)
    def index() -> FileResponse:
        return FileResponse(frontend / "index.html")

    @app.get("/api/config")
    def config() -> dict:
        return {
            "device": str(device), "checkpoint": args.checkpoint, "tokenizer": args.tokenizer,
            "penalty": args.penalty, "temperature": args.temperature, "topK": args.top_k,
            "topP": args.top_p, "maxNewTokens": args.max_new_tokens,
            "checkpoints": checkpoints, "tokenizers": tokenizers,
        }

    @app.post("/api/generate")
    def stream_generation(request: GenerateRequest) -> StreamingResponse:
        question = request.question.strip()
        checkpoint = request.checkpoint or args.checkpoint
        tokenizer = request.tokenizer or args.tokenizer
        if not question:
            raise HTTPException(status_code=400, detail="Question must not be empty.")
        if checkpoint not in checkpoints or tokenizer not in tokenizers:
            raise HTTPException(status_code=400, detail="Choose a checkpoint and tokenizer from the dropdown.")
        settings = {
            "penalty": args.penalty if request.penalty is None else request.penalty,
            "temperature": args.temperature if request.temperature is None else request.temperature,
            "top_k": args.top_k if request.top_k is None else request.top_k,
            "top_p": args.top_p if request.top_p is None else request.top_p,
            "max_new_tokens": args.max_new_tokens if request.max_new_tokens is None else request.max_new_tokens,
        }

        def stream():
            model, encoder = get_model(checkpoint), get_encoder(tokenizer)
            prompt_ids = encoder.encode_chat(question)
            generated = torch.tensor([prompt_ids], device=device)
            yield sse("start", {"question": question, "prompt": prompt_debug(prompt_ids, encoder), "settings": {**settings, "greedy": request.greedy or settings["temperature"] <= 0.0}})
            for step in range(settings["max_new_tokens"]):
                trace: dict = {}
                result = generate(
                    model, generated, max_new_tokens=1, temperature=settings["temperature"],
                    top_k=settings["top_k"], top_p=settings["top_p"], do_sample=not request.greedy,
                    repetition_penalty=settings["penalty"], eos_token_id=encoder.vocab.eos_id,
                    pad_token_id=encoder.vocab.pad_id, on_step=trace.update,
                    trace_top_n=request.top_n if request.probability_visualization else 0,
                )
                token_id = int(result[0, -1])
                yield sse("step", step_event(step + 1, token_id, result, len(prompt_ids), trace, encoder, request, settings))
                generated = result
                if token_id == encoder.vocab.eos_id:
                    break
            yield sse("done", {"generated_text": encoder.decode(generated[0, len(prompt_ids):].tolist())})

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    return app


def step_event(step: int, token_id: int, generated: torch.Tensor, prompt_length: int, trace: dict, encoder: Encoder, request: GenerateRequest, settings: dict) -> dict:
    probability = float(trace["probabilities_selected"][0, 0])
    token = encoder.vocab.decode_id(token_id)
    top = []
    if trace["top_token_ids"] is not None:
        for candidate_id, candidate_probability in zip(trace["top_token_ids"][0], trace["top_probabilities"][0]):
            candidate_id, candidate_probability = int(candidate_id), float(candidate_probability)
            top.append({"token_id": candidate_id, "token": encoder.vocab.decode_id(candidate_id), "text": visible_token(encoder.vocab.decode_id(candidate_id)), "probability": candidate_probability, "logprob": math.log(candidate_probability) if candidate_probability else None, "selected": candidate_id == token_id})
    suffix = generated[0, prompt_length:].tolist()
    data = {"step": step, "token_id": token_id, "token": token, "text": visible_token(token), "probability": probability, "logprob": math.log(probability) if probability else None, "top_tokens": top, "generated_text": encoder.decode(suffix), "eos": token_id == encoder.vocab.eos_id, "penalty": settings["penalty"], "decoding": {**settings, "greedy": bool(trace["greedy"])}}
    if request.debug_metadata:
        data["context"] = prompt_debug(trace["context_ids"][0].tolist(), encoder)
        data["pipeline"] = ["raw logits", "repetition penalty", "temperature" if not trace["greedy"] else "greedy selection", "top-k" if not trace["greedy"] else None, "top-p" if not trace["greedy"] else None, "probability distribution", "selected token"]
    return data


def prompt_debug(ids: list[int], encoder: Encoder) -> list[dict]:
    return [{"position": position, "token_id": token_id, "token": encoder.vocab.decode_id(token_id), "text": visible_token(encoder.vocab.decode_id(token_id))} for position, token_id in enumerate(ids)]


def visible_token(token: str) -> str:
    return "" if token in {"<EOS>", "<PAD>"} else token.replace("▁", " ")


def available_files(root: Path, directory: str, pattern: str, default: str) -> list[str]:
    paths = {Path(default).as_posix()}
    search_root = root / directory
    if search_root.is_dir():
        paths.update(path.relative_to(root).as_posix() for path in search_root.rglob(pattern))
    return sorted(paths)


def sse(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def main() -> None:
    args = parse_args()
    import uvicorn
    print(f"[live-viz] http://{args.host}:{args.port}")
    uvicorn.run(create_app(args), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
