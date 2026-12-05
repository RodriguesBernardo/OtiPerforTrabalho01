# -*- coding: utf-8 -*-
"""Coleta do M1 -- Relatorio 01 (Diagnostico) do servico Tartaruga.

Roda, em uma passada, tudo que as secoes 1 a 6 do template pedem e salva os
dados brutos em `artefatos/`. Nada aqui otimiza o servico: o M1 so diagnostica.

    python roda_baseline.py                 # n = 100 (o que o enunciado exige)
    python roda_baseline.py --n 30          # rodada rapida, para depurar
    python roda_baseline.py --sem-cache     # treina de novo em vez de usar modelo.pt

Saidas em artefatos/:
    ficha_ambiente.txt      secao 2 do template
    amostras.csv            TODAS as latencias medidas (anexo obrigatorio)
    perfil_cprofile.txt     tabela do profiler, por tottime e por cumtime
    resultados.json         todos os numeros, para nao recolar a mao
    chamado_exemplo.txt     o chamado usado nas medicoes de entrada fixa
"""
from __future__ import annotations

import argparse
import cProfile
import hashlib
import io
import json
import os
import pstats
import re
import statistics
import sys
import time
import timeit

# O avaliar_contrato e varias mensagens imprimem acentos e "<=": no Windows o
# stdout nasce em cp1252 e isso derrubaria o script no meio da coleta.
for _fluxo in (sys.stdout, sys.stderr):
    try:
        _fluxo.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

import numpy as np
import torch

from tartaruga import (CONTRATO, HASH_DIM, PRIORIDADES, STOPWORDS, Bancada,
                       avaliar_contrato, custo_mensal, medir,
                       preprocess_ingenuo, preprocess_lento,
                       preprocess_rapido, replicas_para, resumo, tamanho_mb)
from coleta import ficha_ambiente, memoria_processo_mb, salvar_amostras

ARTEFATOS = "artefatos"
RESULTADOS: dict = {}


def titulo(texto):
    print("\n" + "=" * 78)
    print(texto)
    print("=" * 78)


def subtitulo(texto):
    print("\n--- " + texto + " " + "-" * max(0, 72 - len(texto)))


# --------------------------------------------------------------------------
# Medicao intercalada (Aula 1, secao 5)
#
# Medir A n vezes e depois B n vezes deixa a comparacao a merce de qualquer
# coisa que mude no meio (turbo da CPU, outro processo, termica). Intercalar
# espalha o efeito por igual entre as variantes.
# --------------------------------------------------------------------------
def comparar(variantes, rodadas=3, n=12, aquecimento=3):
    acumulado = {nome: [] for nome, _ in variantes}
    for _ in range(rodadas):
        for nome, fn in variantes:
            acumulado[nome] += medir(fn, n=n, aquecimento=aquecimento)
    return acumulado


# --------------------------------------------------------------------------
# Clones do preprocess_lento com UMA mudanca cada (Aula 2, secao 7.2)
#
# Sao o segundo metodo da secao 5 do relatorio: se trocar SO o hash recupera
# quase todo o ganho, o profiler esta confirmado por substituicao.
# --------------------------------------------------------------------------
_CACHE_LOCAL: dict = {}


def _balde_memo(gram):
    v = _CACHE_LOCAL.get(gram)
    if v is None:
        v = _CACHE_LOCAL[gram] = int(hashlib.md5(gram.encode()).hexdigest(), 16) % HASH_DIM
    return v


def _preludio(texto):
    """As etapas iniciais do preprocess_lento, intocadas."""
    t = re.compile(r"[^a-z0-9 ]").sub(" ", texto.lower())
    t = re.compile(r"\s+").sub(" ", t).strip()
    filtradas = [p for p in t.split(" ") if p not in STOPWORDS]
    limpo = ""
    for p in filtradas:
        limpo = limpo + p + " "
    return limpo.strip()


def so_memoizacao(texto):
    """preprocess_lento trocando SO a expressao de hash."""
    limpo = _preludio(texto)
    vet = [0.0] * HASH_DIM
    for n in (3, 4, 5):
        for i in range(len(limpo) - n + 1):
            vet[_balde_memo(limpo[i:i + n])] += 1.0
    norma = sum(v * v for v in vet) ** 0.5
    return [v / norma for v in vet] if norma > 0 else vet


def so_bincount(texto):
    """preprocess_lento trocando SO a acumulacao final."""
    limpo = _preludio(texto)
    baldes = []
    for n in (3, 4, 5):
        for i in range(len(limpo) - n + 1):
            baldes.append(int(hashlib.md5(limpo[i:i + n].encode()).hexdigest(), 16) % HASH_DIM)
    vet = np.bincount(np.asarray(baldes), minlength=HASH_DIM).astype(np.float64)
    nrm = np.linalg.norm(vet)
    return (vet / nrm).astype(np.float32) if nrm > 0 else vet.astype(np.float32)


# ==========================================================================
# 2. Ficha de ambiente
# ==========================================================================
def secao_ficha(extras):
    titulo("SECAO 2 -- FICHA DE AMBIENTE")
    print("Complete a mao o que a sonda nao detecta (o que mais estava rodando")
    print("na maquina, se estava na tomada, instancia na nuvem).\n")
    ficha = ficha_ambiente(mostrar=True, extras=extras)
    with open(os.path.join(ARTEFATOS, "ficha_ambiente.txt"), "w", encoding="utf-8") as f:
        for chave, valor in ficha.items():
            f.write(f"{chave:<22} {valor}\n")
    RESULTADOS["ficha_ambiente"] = {k: str(v) for k, v in ficha.items()}
    return ficha


# ==========================================================================
# 1. Contrato
# ==========================================================================
def secao_contrato():
    titulo("SECAO 1 -- CONTRATO (alvos; a justificativa e de voces)")
    rotulos = (
        ("p95_ms", "latencia p95 fim a fim (ms)"),
        ("throughput_req_s", "throughput de 1 replica (req/s)"),
        ("artefato_mb", "artefato em disco (MB)"),
        ("queda_max_f1_pp", "orcamento de qualidade (p.p. de macro-F1)"),
        ("custo_mensal_usd", "custo mensal de infra (US$)"),
    )
    for chave, rotulo in rotulos:
        print(f"  {rotulo:<46} {CONTRATO[chave]}")
    print("\nO orcamento de qualidade fica REGISTRADO aqui, antes de qualquer")
    print(f"otimizacao: queda de macro-F1 <= {CONTRATO['queda_max_f1_pp']:.1f} p.p., "
          "no pior caso do IC de 95%,")
    print("medida no conjunto de verificacao de 4.000 chamados (b.verificacao()).")
    RESULTADOS["contrato"] = dict(CONTRATO)


# ==========================================================================
# 2. Baseline
# ==========================================================================
def secao_baseline(b, n, rodadas):
    titulo("SECAO 2 -- BASELINE")

    subtitulo("2.a  p95 de um chamado REPETIDO (ruido da maquina)")
    am_fixo = medir(lambda: b.responder_baseline(b.exemplo), n=n, aquecimento=10)
    r_fixo = resumo("baseline / entrada fixa", am_fixo)

    subtitulo("2.b  p95 de chamados VARIADOS (ruido + cauda dos dados)")
    am_var = medir(b.responder_baseline, n=n, aquecimento=10,
                   entradas=b.textos_teste)
    r_var = resumo("baseline / entradas variadas", am_var)

    tam = [len(t) for t in b.textos_teste]
    print(f"\n  chamados de teste: {len(tam)} textos, de {min(tam)} a {max(tam)} "
          f"caracteres (mediana {int(statistics.median(tam))})")
    print(f"  o p95 de entradas variadas e {r_var['p95'] / r_fixo['p95']:.2f}x "
          "o de entrada fixa:")
    print("  a diferenca e a cauda que vem do TAMANHO do chamado, nao da maquina.")
    print("\n  >>> Use o p95 de ENTRADAS VARIADAS no contrato: o cliente manda")
    print("      chamados diferentes, nao o mesmo chamado 400 vezes por segundo.")
    print("      Reporte os dois e diga isso no relatorio.")

    subtitulo(f"2.c  Medicao intercalada: baseline x otimizado ({rodadas} rodadas)")
    print("Aqui so para dimensionar o gargalo; otimizar e M2.\n")
    inter = comparar([
        ("baseline (producao hoje)", lambda: b.responder_baseline(b.exemplo)),
        ("otimizado (so referencia)", lambda: b.responder_otimizado(b.exemplo)),
    ], rodadas=rodadas, n=12, aquecimento=3)
    r_inter = {nome: resumo(nome, am) for nome, am in inter.items()}

    subtitulo("2.d  Veredito contra o contrato (p95 de entradas variadas)")
    p50, p95 = r_var["p50"], r_var["p95"]
    throughput = 1000.0 / p50
    artefato = tamanho_mb(b.modelo)
    f1 = float(b.f1_fp32())
    print(f"throughput (1 replica) = 1000 / p50 = 1000 / {p50:.2f} = "
          f"{throughput:.0f} req/s\n")
    cumpre = avaliar_contrato(p95_ms=p95, throughput=throughput,
                              artefato_mb=artefato, queda_f1_pp=0.0)
    print(f"\n  macro-F1 do baseline (referencia, queda = 0 por definicao): {f1:.4f}")
    print(f"  replicas para o pico de 400 req/s: {replicas_para(throughput):,.0f}")
    print(f"  custo mensal correspondente:       US$ {custo_mensal(throughput):,.0f}")
    print(f"\n  cumpre o contrato em TODAS as dimensoes: {cumpre}")
    print(f"  memoria do processo: {memoria_processo_mb()}")

    RESULTADOS["baseline"] = {
        "entrada_fixa": r_fixo, "entradas_variadas": r_var,
        "intercalado": r_inter, "aquecimento": 10, "n": n,
        "throughput_req_s": throughput, "artefato_mb": artefato,
        "macro_f1": f1, "replicas_pico": replicas_para(throughput),
        "custo_mensal_usd": custo_mensal(throughput),
        "cumpre_contrato": bool(cumpre),
        "chars_min": min(tam), "chars_max": max(tam),
        "chars_mediana": int(statistics.median(tam)),
    }
    amostras = {"baseline_entrada_fixa": am_fixo,
                "baseline_entradas_variadas": am_var}
    amostras.update({"intercalado_" + k: v for k, v in inter.items()})
    return amostras


# ==========================================================================
# 4. Profiling: cronometro, cProfile e teto de Amdahl
# ==========================================================================
def secao_profiling(b, alvo, rodadas):
    titulo("SECAO 4 -- PROFILING E TETO DE AMDAHL")

    # ------------------------------------------------ 4.a cronometro
    subtitulo("4.a  Cronometro: partir o servico pela mao (sem ferramenta)")
    print("A pergunta mais barata de profiling: quanto do tempo e pre-processamento")
    print("e quanto e modelo? Cada componente e medido como o baseline o chama.\n")
    vet_lento = preprocess_lento(alvo)
    x_lento = torch.tensor([vet_lento], dtype=torch.float32)

    def comp_preprocess():
        return preprocess_lento(alvo)

    def comp_tensor():
        return torch.tensor([vet_lento], dtype=torch.float32)

    def comp_modelo():
        b.modelo.train()                       # como em producao: modo treino
        return int(b.modelo(x_lento).argmax(1).item())

    partes = comparar([
        ("servico fim a fim (baseline)", lambda: b.responder_baseline(alvo)),
        ("1. pre-processamento", comp_preprocess),
        ("2. criacao do tensor", comp_tensor),
        ("3. modelo (modo treino)", comp_modelo),
    ], rodadas=rodadas, n=12, aquecimento=3)
    med = {nome: resumo(nome, am) for nome, am in partes.items()}

    total = med["servico fim a fim (baseline)"]["p50"]
    componentes = ["1. pre-processamento", "2. criacao do tensor",
                   "3. modelo (modo treino)"]

    print(f"\n  {'componente':<28} {'p50 (ms)':>10} {'fracao p':>10} {'teto 1/(1-p)':>14}")
    print("  " + "-" * 64)
    amdahl = {}
    for nome in componentes:
        t = med[nome]["p50"]
        p = t / total
        teto = float("inf") if p >= 1 else 1.0 / (1.0 - p)
        amdahl[nome] = {"p50_ms": t, "fracao": p, "teto": teto}
        print(f"  {nome:<28} {t:10.2f} {p:9.1%} {teto:13.2f}x")
    soma = sum(med[nome]["p50"] for nome in componentes)
    resto = total - soma
    print("  " + "-" * 64)
    print(f"  {'TOTAL medido':<28} {total:10.2f} {1.0:9.1%}")
    print(f"  {'soma das partes':<28} {soma:10.2f} {soma / total:9.1%}")
    print(f"  {'residuo (nao atribuido)':<28} {resto:10.2f} {resto / total:9.1%}")
    print("\n  O residuo e overhead de chamada, .train(), .item() e a propria")
    print("  medicao. Se ele for grande, alguma coisa nao foi medida: diga qual.")

    # ------------------------------------------------ 4.b cProfile
    subtitulo("4.b  cProfile: qual FUNCAO, nao qual componente")
    print("tottime = tempo NA funcao, descontadas as que ela chama. Gargalo se")
    print("procura em tottime.\n")
    textos = b.textos_teste[:30]
    perfil = cProfile.Profile()
    perfil.enable()
    for t in textos:
        b.responder_baseline(t)
    perfil.disable()

    def tabela(chave, linhas=12):
        fluxo = io.StringIO()
        pstats.Stats(perfil, stream=fluxo).sort_stats(chave).print_stats(linhas)
        texto = fluxo.getvalue()
        return texto[texto.index("ncalls"):]

    por_tottime = tabela("tottime")
    por_cumtime = tabela("cumtime", 8)
    print(por_tottime)
    with open(os.path.join(ARTEFATOS, "perfil_cprofile.txt"), "w", encoding="utf-8") as f:
        f.write(f"cProfile de responder_baseline sobre {len(textos)} chamados variados\n")
        f.write("\n=== ordenado por tottime ===\n" + por_tottime)
        f.write("\n=== ordenado por cumtime ===\n" + por_cumtime)

    estat = pstats.Stats(perfil)
    total_tt = estat.total_tt
    alvos = ("md5", "hexdigest", "encode")
    hash_s = 0.0
    proprio_lento = 0.0
    for (_arq, _lin, nome), dados in estat.stats.items():
        if any(a in nome.lower() for a in alvos):
            hash_s += dados[2]
        if nome == "preprocess_lento":
            proprio_lento = dados[2]
    print(f"  hash EXPLICITO (md5 + hexdigest + encode): {hash_s / total_tt:6.1%} do tempo")
    print(f"  tottime da propria preprocess_lento:       {proprio_lento / total_tt:6.1%} do tempo")
    print("\n  Atencao (Aula 2, 2.1): `int(h.hexdigest(), 16)` converte 32 digitos")
    print("  hex num inteiro de 128 bits e NAO e chamada de funcao Python, entao")
    print("  o cProfile soma esse custo ao tottime da propria preprocess_lento.")
    print("  Boa parte do que aparece ali e hash tambem -- o gargalo real e maior")
    print("  que a linha do md5 sozinha.")

    # ------------------------------------------------ 4.c custo do profiler
    subtitulo("4.c  Quanto o proprio cProfile distorce")

    def sob_cprofile():
        p = cProfile.Profile()
        p.enable()
        preprocess_lento(alvo)
        p.disable()

    custo = comparar([("sem profiler", comp_preprocess),
                      ("sob cProfile", sob_cprofile)],
                     rodadas=rodadas, n=8, aquecimento=2)
    p_sem = statistics.median(custo["sem profiler"])
    p_com = statistics.median(custo["sob cProfile"])
    fator = p_com / p_sem
    print(f"  preprocess_lento sem profiler: {p_sem:8.2f} ms")
    print(f"  preprocess_lento sob cProfile: {p_com:8.2f} ms   -> {fator:.1f}x mais lento")
    print("\n  A distorcao NAO e uniforme: funcoes pequenas e muito chamadas (o md5")
    print("  por n-grama, ~5.900 por chamado) engordam mais que as outras. E por")
    print("  isso que a fracao lida do cProfile PRECISA de um segundo metodo.")
    print("  Latencia nunca se reporta de dentro do profiler: o profiler diz ONDE,")
    print("  o cronometro diz QUANTO.")

    RESULTADOS["profiling"] = {
        "p50_total_ms": total, "componentes": amdahl,
        "soma_partes_ms": soma, "residuo_ms": resto,
        "fracao_hash_cprofile": hash_s / total_tt,
        "fracao_tottime_preprocess_lento": proprio_lento / total_tt,
        "custo_cprofile_x": fator,
        "p50_sem_profiler_ms": p_sem, "p50_sob_cprofile_ms": p_com,
    }
    amostras = {"componente_" + k: v for k, v in partes.items()}
    amostras.update({"custo_profiler_" + k: v for k, v in custo.items()})
    return amdahl, amostras


# ==========================================================================
# 5. Verificacao do gargalo por um segundo metodo
# ==========================================================================
def secao_segundo_metodo(b, alvo, amdahl, rodadas):
    titulo("SECAO 5 -- VERIFICACAO DO GARGALO POR UM SEGUNDO METODO")

    # ------------------------------------------- 5.a remover o componente
    subtitulo("5.a  Metodo 1: REMOVER o componente e comparar com o teto de Amdahl")
    print("Se o pre-processamento e a fracao p do tempo, zerar o custo dele deve")
    print("dar o ganho que Amdahl preve para s = infinito: 1/(1-p). Distancia")
    print("grande entre previsto e medido acusa erro na atribuicao.\n")
    vet = preprocess_lento(alvo)
    x_pronto = torch.tensor([vet], dtype=torch.float32)

    def servico_sem_preprocess():
        """O mesmo servico, com o vetor de features ja pronto (custo zero)."""
        b.modelo.train()
        return int(b.modelo(x_pronto).argmax(1).item())

    rem = comparar([("servico completo", lambda: b.responder_baseline(alvo)),
                    ("servico SEM pre-processamento", servico_sem_preprocess)],
                   rodadas=rodadas, n=12, aquecimento=3)
    r_rem = {nome: resumo(nome, am) for nome, am in rem.items()}
    p_pre = amdahl["1. pre-processamento"]["fracao"]
    previsto = float("inf") if p_pre >= 1 else 1.0 / (1.0 - p_pre)
    medido = (r_rem["servico completo"]["p50"]
              / r_rem["servico SEM pre-processamento"]["p50"])
    erro = abs(medido - previsto) / previsto if 0 < previsto < float("inf") else float("nan")
    print(f"\n  fracao do pre-processamento (cronometro): {p_pre:.1%}")
    print(f"  ganho PREVISTO por Amdahl (s = inf):      {previsto:.2f}x")
    print(f"  ganho MEDIDO removendo o componente:      {medido:.2f}x")
    print(f"  discrepancia:                             {erro:.1%}")

    # ------------------------------------------- 5.b uma mudanca por vez
    subtitulo("5.b  Metodo 2: SUBSTITUIR uma coisa por vez dentro do preprocess")
    print("Dois clones do preprocess_lento, cada um com UMA mudanca: um troca so")
    print("a expressao de hash (memoizacao), o outro troca so a acumulacao final")
    print("(np.bincount). Quem carrega o ganho e o gargalo.\n")
    for t in b.textos_teste[:200]:
        so_memoizacao(t)                       # aquece o cache de hash local
    print(f"  n-gramas distintos no cache local: {len(_CACHE_LOCAL):,}\n")
    passos = [
        ("lento (producao hoje)", lambda: preprocess_lento(alvo)),
        ("so memoizacao do hash", lambda: so_memoizacao(alvo)),
        ("so bincount na acumulacao", lambda: so_bincount(alvo)),
        ("ingenuo (4 correcoes, sem tocar no hash)", lambda: preprocess_ingenuo(alvo)),
        ("rapido (as duas mudancas)", lambda: preprocess_rapido(alvo)),
    ]
    acc = comparar(passos, rodadas=rodadas, n=12, aquecimento=3)
    r_passos = {nome: resumo(nome, acc[nome]) for nome, _ in passos}
    base = r_passos["lento (producao hoje)"]["p50"]
    print()
    ganhos = {}
    for nome, _ in passos[1:]:
        g = base / r_passos[nome]["p50"]
        ganhos[nome] = g
        print(f"  {nome:<42} ganho de {g:5.1f}x")
    print("\n  Leitura: o clone que mexe SO no hash recupera a maior parte do ganho,")
    print("  e o 'ingenuo' -- que corrige regex, stopwords, concatenacao e lista")
    print("  mas NAO toca no hash -- quase nao anda. Consertar tudo em volta do")
    print("  gargalo nao move o gargalo. Isso CONFIRMA o cProfile por outro caminho.")

    # ------------------------------------------- 5.c equivalencia
    subtitulo("5.c  Prova de equivalencia (as variantes medem a mesma coisa?)")
    referencia = np.asarray(preprocess_lento(alvo), dtype=np.float32)
    equiv = {}
    for nome, fn in (("so_memoizacao", so_memoizacao),
                     ("so_bincount", so_bincount),
                     ("preprocess_ingenuo", preprocess_ingenuo),
                     ("preprocess_rapido", preprocess_rapido)):
        saida = np.asarray(fn(alvo), dtype=np.float32)
        igual = bool(np.allclose(referencia, saida, atol=1e-6))
        dif = float(np.max(np.abs(referencia - saida)))
        equiv[nome] = {"identica": igual, "dif_max": dif}
        print(f"  {nome:<22} saida identica: {str(igual):<5}  dif. max: {dif:.2e}")
    print("\n  Importa porque so se compara latencia de coisas que calculam o mesmo")
    print("  vetor. Variante que MUDA a saida (turbo, numba) exige retreino e")
    print("  verificacao de qualidade -- e isso e M2, nao M1.")

    RESULTADOS["segundo_metodo"] = {
        "remocao": {"fracao_preprocess": p_pre, "ganho_previsto": previsto,
                    "ganho_medido": medido, "discrepancia": erro,
                    "medidas": r_rem},
        "uma_mudanca_por_vez": {"medidas": r_passos, "ganhos": ganhos},
        "equivalencia": equiv,
    }
    amostras = {"remocao_" + k: v for k, v in rem.items()}
    amostras.update({"metodo2_" + k: v for k, v in acc.items()})
    return amostras


# ==========================================================================
# 6. Hipotese da IA
# ==========================================================================
def secao_hipotese_ia(b, n):
    titulo("SECAO 6 -- HIPOTESE DA IA")
    print("Sugestao registrada na Aula 1 (secao 10.2). Um assistente, perguntado")
    print("como medir a latencia deste servico, respondeu:\n")
    print("      media = timeit.timeit(fn, number=100) / 100\n")
    print("Afirmacao mensuravel: a media de 100 execucoes do timeit descreve a")
    print("latencia do servico -- e serve para conferir o contrato, que pede p95.\n")

    def servico():
        return b.responder_baseline(b.exemplo)

    media_timeit = timeit.timeit(servico, number=100) / 100 * 1000.0
    am = medir(servico, n=n, aquecimento=10)
    r = resumo("baseline / entrada fixa", am)
    media_amostras = statistics.mean(am)

    print(f"\n  {'grandeza':<38} {'valor (ms)':>12}")
    print("  " + "-" * 52)
    print(f"  {'media do timeit (como a IA sugeriu)':<38} {media_timeit:12.2f}")
    print(f"  {'media das amostras':<38} {media_amostras:12.2f}")
    print(f"  {'p50 medido':<38} {r['p50']:12.2f}")
    print(f"  {'p95 medido (o que o contrato pede)':<38} {r['p95']:12.2f}")
    print(f"\n  distancia media_timeit -> p50: {abs(media_timeit - r['p50']) / r['p50']:6.1%}")
    print(f"  distancia media_timeit -> p95: {abs(media_timeit - r['p95']) / r['p95']:6.1%}")
    print(f"  CV das amostras: {r['cv']:.1f}%")
    print("\n  VEREDITO: a sugestao da IA mede a coisa errada para este contrato.")
    print("  O timeit (a) devolve media, que nao e p95; (b) nao separa aquecimento")
    print("  das amostras; (c) nao reporta dispersao, entao nao da para saber")
    print("  quanto do numero e ruido de ambiente. Hipotese REFUTADA pela medicao.")
    print("  Registrem no relatorio o prompt, a ferramenta/modelo e a data.")

    RESULTADOS["hipotese_ia"] = {
        "sugestao": "media = timeit.timeit(fn, number=100) / 100",
        "media_timeit_ms": media_timeit, "p50_ms": r["p50"], "p95_ms": r["p95"],
        "media_amostras_ms": media_amostras, "cv_pct": r["cv"],
        "veredito": "refutada: mede media, o contrato pede p95",
    }
    return {"hipotese_ia_baseline": am}


# ==========================================================================
# Tabelas prontas para colar no template
# ==========================================================================
def imprimir_tabelas():
    titulo("TABELAS PARA COLAR NO TEMPLATE")
    bl = RESULTADOS["baseline"]
    pf = RESULTADOS["profiling"]

    print("\n### 2. Baseline -- Medicoes\n")
    print("| Variante | n | Aquec. | p50 (ms) | p95 (ms) | CV (%) | req/s (1000/p50) |")
    print("|---|---|---|---|---|---|---|")
    for chave, rotulo in (("entrada_fixa", "baseline / chamado repetido"),
                          ("entradas_variadas", "baseline / chamados variados")):
        r = bl[chave]
        print(f"| {rotulo} | {r['n']} | 10 | {r['p50']:.2f} | {r['p95']:.2f} "
              f"| {r['cv']:.1f} | {1000 / r['p50']:.0f} |")

    print("\n### 4. Profiling e teto de Amdahl\n")
    print("| Componente | Tempo (ms) | Fracao p | Teto 1/(1-p) |")
    print("|---|---|---|---|")
    for nome, d in pf["componentes"].items():
        print(f"| {nome} | {d['p50_ms']:.2f} | {d['fracao']:.1%} | {d['teto']:.2f}x |")
    print(f"| (residuo nao atribuido) | {pf['residuo_ms']:.2f} "
          f"| {pf['residuo_ms'] / pf['p50_total_ms']:.1%} | - |")
    print(f"| **TOTAL fim a fim** | **{pf['p50_total_ms']:.2f}** | **100%** | - |")

    sm = RESULTADOS["segundo_metodo"]["remocao"]
    ganhos = RESULTADOS["segundo_metodo"]["uma_mudanca_por_vez"]["ganhos"]
    print("\n### 5. Verificacao por segundo metodo\n")
    print(f"- **Metodo 1 (remover o componente):** previsto por Amdahl "
          f"{sm['ganho_previsto']:.2f}x, medido {sm['ganho_medido']:.2f}x "
          f"(discrepancia {sm['discrepancia']:.1%}).")
    melhor = max(ganhos.items(), key=lambda kv: kv[1])
    print(f"- **Metodo 2 (uma mudanca por vez):** a mudanca que mais rende e "
          f"'{melhor[0]}', com {melhor[1]:.1f}x.")

    ia = RESULTADOS["hipotese_ia"]
    print("\n### 6. Hipotese da IA\n")
    print("| Afirmacao mensuravel | Previsao | Medido | Veredito |")
    print("|---|---|---|---|")
    print(f"| a media do timeit descreve a latencia do servico | media ~ p95 "
          f"| media {ia['media_timeit_ms']:.2f} ms vs p95 {ia['p95_ms']:.2f} ms "
          f"| REFUTADA |")


def main():
    ap = argparse.ArgumentParser(description="Coleta do M1 (Relatorio 01).")
    ap.add_argument("--n", type=int, default=100,
                    help="amostras por medicao (o enunciado pede n >= 100)")
    ap.add_argument("--rodadas", type=int, default=3,
                    help="rodadas das comparacoes intercaladas")
    ap.add_argument("--sem-cache", action="store_true",
                    help="treina de novo em vez de usar artefatos/modelo.pt")
    ap.add_argument("--threads", type=int, default=None,
                    help="torch.set_num_threads (default: min(4, nucleos))")
    args = ap.parse_args()

    if args.n < 100:
        print(f"AVISO: n = {args.n}. O relatorio exige n >= 100 para falar de p95.\n")

    os.makedirs(ARTEFATOS, exist_ok=True)
    threads = args.threads or min(4, os.cpu_count() or 1)
    torch.set_num_threads(threads)

    t_inicio = time.perf_counter()
    secao_ficha({"threads_torch_fixado": threads, "n_amostras": args.n,
                 "rodadas_intercaladas": args.rodadas})
    secao_contrato()

    titulo("PREPARANDO A BANCADA (gera 3.200 chamados e treina; ~35 s em CPU)")
    cache = None if args.sem_cache else os.path.join(ARTEFATOS, "modelo.pt")
    b = Bancada().preparar(cache=cache)
    alvo = b.exemplo
    with open(os.path.join(ARTEFATOS, "chamado_exemplo.txt"), "w", encoding="utf-8") as f:
        f.write(alvo)
    print(f"\nchamado de exemplo: {len(alvo)} caracteres")
    print(f"prioridade prevista: {PRIORIDADES[b.responder_otimizado(alvo)]}")

    titulo("SECAO 3 -- SUPOSICAO PREVIA  (escreva ANTES de ler o que vem abaixo)")
    print("Abra o relatorio agora e preencha a secao 3:")
    print("  'Apostamos que o gargalo e: ______, porque ______.'")
    print("\nSe voces ja leram o perfil, digam isso no relatorio. A secao 3 vale")
    print("pela honestidade do registro, nao por ter acertado.")

    amostras = {}
    amostras.update(secao_baseline(b, args.n, args.rodadas))
    amdahl, am_prof = secao_profiling(b, alvo, args.rodadas)
    amostras.update(am_prof)
    amostras.update(secao_segundo_metodo(b, alvo, amdahl, args.rodadas))
    amostras.update(secao_hipotese_ia(b, args.n))

    salvar_amostras(os.path.join(ARTEFATOS, "amostras.csv"), amostras)
    with open(os.path.join(ARTEFATOS, "resultados.json"), "w", encoding="utf-8") as f:
        json.dump(RESULTADOS, f, indent=2, ensure_ascii=False, default=str)

    imprimir_tabelas()

    titulo("ARQUIVOS GERADOS")
    for nome in sorted(os.listdir(ARTEFATOS)):
        caminho = os.path.join(ARTEFATOS, nome)
        print(f"  {caminho:<40} {os.path.getsize(caminho) / 1024:8.1f} KB")
    n_linhas = sum(len(v) for v in amostras.values())
    print(f"\n  amostras.csv tem {n_linhas:,} latencias em {len(amostras)} "
          "variantes -- este e o anexo de dados brutos.")
    print(f"\ntempo total da coleta: {time.perf_counter() - t_inicio:.0f} s")
    print("\nFALTA FAZER A MAO: secao 0 (sintese), as justificativas do contrato,")
    print("a secao 3 (suposicao previa) e o registro do prompt/modelo/data da IA.")


if __name__ == "__main__":
    main()
