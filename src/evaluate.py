"""Devolve o BPB (bits por byte) de um checkpoint sobre um arquivo de texto.

Mesma conta da validação do treino:
  - o texto é dividido em documentos pelo separador <|endoftext|> (sem separador, o arquivo
    inteiro é um documento) e cada documento recebe <|endoftext|> no fim;
  - janelas de 256 tokens sem sobreposição; os tokens finais que não completam uma janela
    ficam de fora;
  - BPB = soma das losses (nats) / (ln 2 * bytes dos tokens-alvo avaliados).

Uso: python evaluate.py --modelo vanilla --checkpoint vanilla_final.pt --texto val.txt \
                        --tokenizer meu_tokenizer_16k.json
"""
import argparse
import hashlib
import json
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, Dataset

SEP = "\n<|endoftext|>\n"          # separador de documentos nos arquivos .txt
GPT_CONFIG = {"vocab_size": 16000, "context_length": 256, "emb_dim": 256,
              "n_heads": 4, "n_layers": 4, "drop_rate": 0.1, "qkv_bias": False}


class TokenizadorUFCG:
    """Envolve o tokenizador da Hugging Face (mesma interface do notebook)."""
    def __init__(self, caminho):
        self.tok = Tokenizer.from_file(caminho)
        self.eot_id = self.tok.token_to_id("<|endoftext|>")
        self.n_vocab = self.tok.get_vocab_size()

    def encode_batch(self, textos):
        return [e.ids for e in self.tok.encode_batch(textos)]

    def decode(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=False)


class RMSNorm(nn.Module):
    """Mesmo RMSNorm do notebook (sem média e sem deslocamento)."""
    def __init__(self, emb_dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x):
        x32 = x.float()
        rms = torch.sqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (self.scale * (x32 / rms)).to(x.dtype)


def trocar_layernorm_por_rmsnorm(model):
    for nome, filho in model.named_children():
        if filho.__class__.__name__ == "LayerNorm":
            setattr(model, nome, RMSNorm(GPT_CONFIG["emb_dim"]))
        else:
            trocar_layernorm_por_rmsnorm(filho)
    return model


class GPTDatasetTokens(Dataset):
    """Janelas sem sobreposição de um array de ids (entrada e alvo deslocado 1 posição)."""
    def __init__(self, token_ids, max_length, stride):
        self.ids = torch.from_numpy(token_ids.astype(np.int64))
        self.max_length, self.stride = max_length, stride
        self.n = len(range(0, len(token_ids) - max_length, stride))

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        i = idx * self.stride
        return self.ids[i:i + self.max_length], self.ids[i + 1:i + self.max_length + 1]


def sha256(caminho):
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for parte in iter(lambda: f.read(1 << 20), b""):
            h.update(parte)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modelo", required=True, choices=["vanilla", "rmsnorm"])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--texto", required=True, help="arquivo de texto a avaliar")
    p.add_argument("--tokenizer", default="meu_tokenizer_16k.json")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--fp32", action="store_true", help="não usa fp16 (padrão: fp16 em GPU, como no treino)")
    p.add_argument("--saida", default=None, help="grava o resultado em JSON")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = TokenizadorUFCG(args.tokenizer)
    assert tokenizer.n_vocab == GPT_CONFIG["vocab_size"] and tokenizer.eot_id == 0, "tokenizador incompatível"
    L = GPT_CONFIG["context_length"]

    # Modelo (mesma criação do notebook) e pesos do checkpoint
    torch.manual_seed(123)
    from llms_from_scratch.ch04 import GPTModel
    model = GPTModel(GPT_CONFIG)
    if args.modelo == "rmsnorm":
        model = trocar_layernorm_por_rmsnorm(model)
    model = model.to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"])
    model.eval()

    # Texto -> documentos -> ids (com <|endoftext|> no fim de cada documento)
    with open(args.texto, encoding="utf-8") as f:
        docs = [d for d in f.read().split(SEP) if d.strip()]
    pedacos = []
    for i in range(0, len(docs), 1000):
        for ids in tokenizer.encode_batch(docs[i:i + 1000]):
            pedacos.append(np.asarray(ids + [tokenizer.eot_id], dtype=np.uint16))
    if not pedacos:
        raise SystemExit("Texto vazio")
    ids = np.concatenate(pedacos)

    ds = GPTDatasetTokens(ids, L, L)
    if len(ds) == 0:
        raise SystemExit(f"texto curto demais: {len(ids)} tokens (mínimo: {L + 1})")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=0)

    # Bytes UTF-8 de cada token do vocabulário (o separador conta 1), como no notebook
    bytes_por_token = torch.tensor([len(tokenizer.decode([i]).encode("utf-8")) for i in range(tokenizer.n_vocab)])
    bytes_por_token[tokenizer.eot_id] = 1

    usa_amp = device.type == "cuda" and not args.fp32
    soma_loss, n_tokens, n_bytes = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=usa_amp):
                logits = model(xb)
            soma_loss += F.cross_entropy(logits.float().flatten(0, 1), yb.flatten(), reduction="sum").item()
            n_tokens += yb.numel()
            n_bytes += bytes_por_token[yb.cpu()].sum().item()

    loss = soma_loss / n_tokens
    res = {"checkpoint": args.checkpoint, "sha256": sha256(args.checkpoint), "texto": args.texto,
           "modelo": args.modelo, "documentos": len(docs), "tokens_no_texto": int(len(ids)),
           "tokens_avaliados": n_tokens, "bytes_avaliados": int(n_bytes),
           "loss": loss, "ppl": math.exp(loss), "bpb": soma_loss / (math.log(2) * n_bytes),
           "precisao": "fp16" if usa_amp else "fp32", "dispositivo": str(device)}
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"\nBPB: {res['bpb']:.4f}")
    if args.saida:
        with open(args.saida, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
