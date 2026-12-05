import csv, glob, os, shutil

MOVIMENTOS = [  # (origem, pasta de destino)
    ("A New Benchmark*.pdf", "docs/referencias"),
    ("docs/entendendo_meu_trabalho.md", "docs/notas"),
    ("docs/main.*", "docs/artigo"),
    ("docs/refs.bib", "docs/artigo"),
    ("docs/sbc.sty", "docs/artigo"),
    ("docs/sections", "docs/artigo"),
    ("experiments/baseline_results.md", "experiments/exec1_baseline"),
    ("experiments/results_aes_enem_on_aes_enem.*", "experiments/exec1_baseline"),
    ("experiments/results_aes_enem_notebook.*", "experiments/exec2_ajustada"),
    ("experiments/results_aes_enem_on_essay_br*", "experiments/essaybr"),
    ("experiments/results_microsoft_mdeberta*", "experiments/falhas"),
    ("notebooks/*", "notebooks_anteriores"),
    ("src/models/bertimbau_module_2.ipynb", "notebooks_anteriores"),
    ("lightning_logs", "arquivo"),
    ("check_ckpt.py", "arquivo"),
]
TROCAS = [  # caminhos citados nos textos
    ("experiments/baseline_results.md", "experiments/exec1_baseline/baseline_results.md"),
    ("notebooks/01_baseline_replication.ipynb", "notebooks_anteriores/01_baseline_replication.ipynb"),
    ("notebooks/treinando_essay_br.ipynb", "notebooks_anteriores/treinando_essay_br.ipynb"),
    ("src/models/bertimbau_module_2.ipynb", "notebooks_anteriores/bertimbau_module_2.ipynb"),
    ("docs/sections/", "docs/artigo/sections/"),
    ("docs/main.", "docs/artigo/main."),
    ("(template SBC)", "(template SBC, em docs/artigo/)"),
]
TEXTOS = ["README.md", ".gitignore", "docs/notas/entendendo_meu_trabalho.md"]


def planejar(raiz):
    plano = []
    for padrao, pasta in MOVIMENTOS:
        for origem in sorted(glob.glob(os.path.join(glob.escape(raiz), padrao))):
            rel = os.path.relpath(origem, raiz).replace(os.sep, "/")
            plano.append((rel, f"{pasta}/{os.path.basename(origem)}"))
    return plano


def executar(raiz, simular=True):
    plano = planejar(raiz)
    for origem, destino in plano:
        a, b = os.path.join(raiz, origem), os.path.join(raiz, destino)
        if os.path.exists(b):
            print("PULADO (destino já existe):", origem)
            continue
        print(("[simulação] " if simular else "movido: ") + f"{origem} -> {destino}")
        if not simular:
            os.makedirs(os.path.dirname(b), exist_ok=True)
            os.rename(a, b)  # só renomeia: não copia, não apaga, não sobrescreve
            registro = os.path.join(raiz, "arquivo", "movimentos.csv")
            os.makedirs(os.path.dirname(registro), exist_ok=True)
            with open(registro, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([origem, destino])
    if simular:
        print(len(plano), "itens a mover. Nada foi alterado.")
        return
    for nome in TEXTOS:
        caminho = os.path.join(raiz, nome)
        if not os.path.exists(caminho):
            continue
        with open(caminho, encoding="utf-8", newline="") as f:
            antigo = f.read()
        novo = antigo
        for de, para in TROCAS:
            if para not in novo:
                novo = novo.replace(de, para)
        if novo == antigo:
            continue
        copia = os.path.join(raiz, "arquivo", "antes_da_reorganizacao", nome.replace("/", "__"))
        os.makedirs(os.path.dirname(copia), exist_ok=True)
        if not os.path.exists(copia):
            shutil.copyfile(caminho, copia)
        with open(caminho, "w", encoding="utf-8", newline="") as f:
            f.write(novo)
        print("caminhos atualizados em", nome)
