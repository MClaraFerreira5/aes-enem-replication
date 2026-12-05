"""Código compartilhado pelos notebooks de notebooks_colab/.

Não depende de src/ nem altera os checkpoints existentes. Tudo o que é gerado
vai para experiments/rodada_final/. O torch só é importado nas funções que usam modelo.
"""
import ast
import itertools
import os
import random
import re
import time

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

MODELO_HF = "neuralmind/bert-base-portuguese-cased"
COMPS = ["c1", "c2", "c3", "c4", "c5"]
SEEDS = [42, 43, 44]
PROJETO = SAIDA = PRED = None


def configurar(projeto):
    global PROJETO, SAIDA, PRED
    PROJETO = projeto
    SAIDA = os.path.join(projeto, "experiments", "rodada_final")
    PRED = os.path.join(SAIDA, "pred")
    os.makedirs(PRED, exist_ok=True)
    print("Projeto:", PROJETO)
    print("Saídas :", SAIDA)


# ------------------------------------------------------------------ dados
def carregar_aes(split):
    """split = train | val | test. Colunas usadas: id_prompt, essay_text, c1_score..c5_score."""
    return pd.read_parquet(os.path.join(PROJETO, "data/processed/aes_enem", f"{split}.parquet"))


def classes(df, comp):
    """Nota da competência como classe 0..5."""
    return np.clip(df[f"{comp}_score"].to_numpy() // 40, 0, 5).astype(int)


def _texto(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return "\n".join(map(str, v))
    t = str(v)
    if t.startswith("["):
        try:
            p = ast.literal_eval(t)
            if isinstance(p, (list, tuple)):
                return "\n".join(map(str, p))
        except (ValueError, SyntaxError):
            pass
    return t


def _janelas(texto, k=8):
    w = re.findall(r"\w+", str(texto).lower())
    return {" ".join(w[i:i + k]) for i in range(max(len(w) - k + 1, 0))}


def carregar_essaybr():
    """EssayBR sem as redações que também estão no AES-ENEM (mesma regra de src/data/preprocessing.py)."""
    df = pd.read_parquet(os.path.join(PROJETO, "data/processed/essay_br/clean_essay_br.parquet"))
    df["essay_text"] = df["essay"].map(_texto)
    for c in COMPS:
        df[f"{c}_score"] = df[c].astype(float)
    vistas = set()
    for s in ("train", "val", "test"):
        for t in carregar_aes(s)["essay_text"]:
            vistas |= _janelas(t)

    def repetida(t):
        j = _janelas(t)
        return bool(j) and len(j & vistas) / len(j) > 0.3

    rep = df["essay_text"].map(repetida)
    print(f"EssayBR: {len(df)} redações, {int(rep.sum())} repetidas, {int((~rep).sum())} avaliadas "
          "(antes: 383 e 6194)")
    return df[~rep].reset_index(drop=True)


# ------------------------------------------------------------------ subconjuntos sem divergência
def mascara_sem_divergencia(df, modo, comp=None):
    """modo='competencia': mantém a redação se as notas da competência diferem no máximo 80.
    modo='redacao': mantém só se nenhum par de anotações diverge (competência > 80 ou total > 100)."""
    keep = np.zeros(len(df), dtype=bool)
    pos = df.reset_index(drop=True)
    for _, g in pos.groupby(["id_prompt", "essay_text"], sort=False):
        notas = np.stack([classes(g, c) * 40 for c in COMPS], axis=1)
        if modo == "competencia":
            col = notas[:, COMPS.index(comp)]
            ok = col.max() - col.min() <= 80
        else:
            ok = not any(abs(a.sum() - b.sum()) > 100 or np.abs(a - b).max() > 80
                         for a, b in itertools.combinations(notas, 2))
        keep[g.index] = ok
    return keep


# ------------------------------------------------------------------ métricas
def metricas(y, p, total=False):
    """y e p em pontos (0..200 por competência, 0..1000 no total)."""
    y = np.rint(np.asarray(y)).astype(int)
    p = np.rint(np.asarray(p)).astype(int)
    rotulos = list(range(0, (1000 if total else 200) + 1, 40))
    if len(np.unique(p)) == 1:
        qwk = 0.0
    else:
        qwk = float(cohen_kappa_score(y, p, labels=rotulos, weights="quadratic"))
    erro = np.abs(y - p)
    return {"ACC": 100 * float((y == p).mean()),
            "RMSE": float(np.sqrt(((y - p) ** 2).mean())),
            "QWK": qwk,
            "DIV": 100 * float((erro > (100 if total else 80)).mean()),
            "n": len(y)}


# ------------------------------------------------------------------ previsões em disco
def arquivo_pred(modelo, base, comp, seed):
    return os.path.join(PRED, f"{modelo}__{base}__{comp}__s{seed}.csv")


def salvar_pred(modelo, base, comp, seed, y_classe, classe, esperado):
    pd.DataFrame({"y": np.asarray(y_classe) * 40, "pred": np.asarray(classe) * 40,
                  "esperado": esperado}).to_csv(arquivo_pred(modelo, base, comp, seed), index=False)


def avaliar(modelo, base, df, seeds, comps=COMPS):
    """Lê as previsões salvas e calcula média, desvio-padrão (populacional) e ensemble.
    base = 'aes' (calcula também os subconjuntos sem divergência) ou 'essaybr'."""
    comps = [c for c in comps
             if all(os.path.exists(arquivo_pred(modelo, base, c, s)) for s in seeds)]
    if not comps:
        print(f"Sem previsões para {modelo}/{base}")
        return pd.DataFrame()
    dados = {(c, s): pd.read_csv(arquivo_pred(modelo, base, c, s)) for c in comps for s in seeds}
    for (c, s), d in dados.items():
        assert len(d) == len(df), f"{modelo} {base} {c} s{s}: {len(d)} previsões para {len(df)} linhas"
        assert (d["y"].to_numpy() == classes(df, c) * 40).all(), f"{modelo} {c} s{s}: ordem dos dados mudou"
    y = {c: classes(df, c) * 40 for c in comps}
    por_seed = {s: {c: dados[c, s]["pred"].to_numpy() for c in comps} for s in seeds}
    ens = {c: np.clip(np.rint(np.mean([dados[c, s]["esperado"] for s in seeds], axis=0)), 0, 5) * 40
           for c in comps}

    subconjuntos = ["completo"] + (["sem_div_competencia", "sem_div_redacao"] if base == "aes" else [])
    linhas = []
    for sub in subconjuntos:
        alvos = list(comps)
        if len(comps) == 5 and sub != "sem_div_competencia":
            alvos.append("total")
        for alvo in alvos:
            if sub == "completo":
                m = np.ones(len(df), dtype=bool)
            elif sub == "sem_div_competencia":
                m = mascara_sem_divergencia(df, "competencia", alvo)
            else:
                m = mascara_sem_divergencia(df, "redacao")

            def calc(pred):
                if alvo == "total":
                    return metricas(sum(y[c] for c in comps)[m], sum(pred[c] for c in comps)[m], total=True)
                return metricas(y[alvo][m], pred[alvo][m])

            runs = pd.DataFrame([calc(por_seed[s]) for s in seeds])
            for tipo, vals in (("media", runs.mean()), ("dp", runs.std(ddof=0)), ("ensemble", calc(ens))):
                linha = {"modelo": modelo, "base": base, "subconjunto": sub, "alvo": alvo, "tipo": tipo}
                linha.update({k: float(vals[k]) for k in ("ACC", "RMSE", "QWK", "DIV")})
                linha["n"] = int(m.sum())
                linhas.append(linha)
    res = pd.DataFrame(linhas)
    res.to_csv(os.path.join(SAIDA, f"metricas__{modelo}__{base}.csv"), index=False)
    return res


def mostrar(res):
    if len(res):
        v = res[res.tipo != "dp"].drop(columns=["modelo", "base"])
        print(v.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


# ------------------------------------------------------------------ modelo (torch)
def criar_modelo(tipo):
    """tipo = ordinal | classificacao | regressao. Mesmos nomes de camadas dos checkpoints antigos."""
    import torch.nn as nn
    from transformers import AutoModel

    saidas = {"ordinal": 5, "classificacao": 6, "regressao": 1}[tipo]

    class Modelo(nn.Module):
        def __init__(self):
            super().__init__()
            self.bert = AutoModel.from_pretrained(MODELO_HF)
            self.dropout = nn.Dropout(0.2)
            self.classifier = nn.Linear(self.bert.config.hidden_size, saidas)

        def forward(self, input_ids, attention_mask):
            h = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
            return self.classifier(self.dropout(h.float()))

    return Modelo()


def carregar_checkpoint(caminho):
    """Carrega um .ckpt do PyTorch Lightning (execuções 1 e 2). Só abra arquivos que você mesma gerou."""
    import torch
    estado = torch.load(caminho, map_location="cpu", weights_only=False)["state_dict"]
    modelo = criar_modelo("ordinal")
    faltando, sobrando = modelo.load_state_dict(estado, strict=False)
    faltando = [k for k in faltando if not k.endswith("position_ids")]
    sobrando = [k for k in sobrando if not k.endswith("position_ids")]
    assert not faltando and not sobrando, f"Checkpoint incompatível: faltam {faltando[:5]}, sobram {sobrando[:5]}"
    return modelo


def tokenizar(textos):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELO_HF)
    return tok([str(t) for t in textos], truncation=True, padding="max_length",
               max_length=512, return_tensors="pt")


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def prever(modelo, tipo, enc, batch=32):
    """Retorna (classe prevista 0..5, valor esperado 0..5)."""
    import torch
    modelo.to(_device()).eval()
    saidas = []
    with torch.no_grad():
        for i in range(0, len(enc["input_ids"]), batch):
            saidas.append(modelo(enc["input_ids"][i:i + batch].to(_device()),
                                 enc["attention_mask"][i:i + batch].to(_device())).float().cpu())
    z = torch.cat(saidas)
    assert torch.isfinite(z).all(), "Saída com NaN/inf: o modelo divergiu"
    if tipo == "ordinal":
        prob = torch.cumprod(torch.sigmoid(z), dim=1)
        return (prob > 0.5).sum(1).numpy(), prob.sum(1).numpy()
    if tipo == "classificacao":
        prob = torch.softmax(z, dim=1)
        return z.argmax(1).numpy(), (prob * torch.arange(6)).sum(1).numpy()
    v = z.squeeze(-1).clamp(0, 5)
    return v.round().long().numpy(), v.numpy()


def treinar(tipo, enc_tr, y_tr, enc_va, y_va, seed, lr=1e-4, batch=16, paciencia=3,
            max_epocas=20, weight_decay=0.01):
    """Parada antecipada pelo QWK de validação. Devolve (modelo na melhor época, informações)."""
    import torch
    import torch.nn.functional as F
    from coral_pytorch.losses import corn_loss

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    dev = _device()
    modelo = criar_modelo(tipo).to(dev)
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=weight_decay)
    escala = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    y_tr = torch.as_tensor(np.asarray(y_tr), dtype=torch.long)
    gerador = torch.Generator().manual_seed(seed)
    melhor, melhor_estado, melhor_epoca, sem_melhora, inicio = -np.inf, None, 0, 0, time.time()

    for epoca in range(1, max_epocas + 1):
        modelo.train()
        perda_total = 0.0
        for idx in torch.randperm(len(y_tr), generator=gerador).split(batch):
            y = y_tr[idx].to(dev)
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                z = modelo(enc_tr["input_ids"][idx].to(dev), enc_tr["attention_mask"][idx].to(dev))
            z = z.float()
            if tipo == "ordinal":
                perda = corn_loss(z, y, num_classes=6)
            elif tipo == "classificacao":
                perda = F.cross_entropy(z, y)
            else:
                perda = F.mse_loss(z.squeeze(-1), y.float())
            assert torch.isfinite(perda), f"Perda NaN/inf na época {epoca}"
            opt.zero_grad()
            escala.scale(perda).backward()
            escala.step(opt)
            escala.update()
            perda_total += perda.item() * len(idx)

        classe, _ = prever(modelo, tipo, enc_va)
        qwk = metricas(np.asarray(y_va) * 40, classe * 40)["QWK"]
        print(f"  época {epoca:2d} | perda treino {perda_total / len(y_tr):.4f} | QWK val {qwk:.4f}")
        if qwk > melhor:
            melhor, melhor_epoca, sem_melhora = qwk, epoca, 0
            melhor_estado = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
        else:
            sem_melhora += 1
            if sem_melhora >= paciencia:
                break

    modelo.load_state_dict(melhor_estado)
    return modelo, {"qwk_val": melhor, "melhor_epoca": melhor_epoca, "epocas": epoca,
                    "segundos": round(time.time() - inicio, 1)}


def rodar_experimento(modelo_nome, tipo, prever_essaybr=False, seeds=SEEDS, comps=COMPS, **hp):
    """Treina um modelo por (competência, semente) e salva as previsões.
    Pode ser interrompido: ao rodar de novo, pula o que já foi salvo."""
    import gc
    import torch

    tr, va, te = carregar_aes("train"), carregar_aes("val"), carregar_aes("test")
    enc_tr, enc_va, enc_te = (tokenizar(d["essay_text"]) for d in (tr, va, te))
    eb = carregar_essaybr() if prever_essaybr else None
    enc_eb = tokenizar(eb["essay_text"]) if prever_essaybr else None
    log = os.path.join(SAIDA, f"treinos__{modelo_nome}.csv")

    for comp in comps:
        for seed in seeds:
            feito = os.path.exists(arquivo_pred(modelo_nome, "aes", comp, seed)) and (
                not prever_essaybr or os.path.exists(arquivo_pred(modelo_nome, "essaybr", comp, seed)))
            if feito:
                print(f"{modelo_nome} {comp} s{seed}: já feito")
                continue
            print(f"\n== {modelo_nome} | {comp} | semente {seed} ==")
            m, info = treinar(tipo, enc_tr, classes(tr, comp), enc_va, classes(va, comp), seed, **hp)
            if prever_essaybr:
                salvar_pred(modelo_nome, "essaybr", comp, seed, classes(eb, comp), *prever(m, tipo, enc_eb))
            classe, esperado = prever(m, tipo, enc_te)
            salvar_pred(modelo_nome, "aes", comp, seed, classes(te, comp), classe, esperado)
            if len(np.unique(classe)) == 1:
                print("  ATENÇÃO: o modelo previu a mesma nota para todo o teste")
            info.update({"competencia": comp, "seed": seed, **hp})
            pd.DataFrame([info]).to_csv(log, mode="a", header=not os.path.exists(log), index=False)
            del m
            gc.collect()
            torch.cuda.empty_cache()
