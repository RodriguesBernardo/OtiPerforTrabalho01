import csv
import json
import os
import sys

for _fluxo in (sys.stdout, sys.stderr):
    try:
        _fluxo.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

import torch

from tartaruga import Bancada, f1_macro, f1_por_classe, prever

ARTEFATOS = "artefatos"


def main():
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    b = Bancada().preparar(cache=os.path.join(ARTEFATOS, "modelo.pt"))

    y_teste = b.y_teste.numpy()
    pred_teste = prever(b.modelo, b.X_teste)

    X_ver, y_ver = b.verificacao()
    pred_ver = prever(b.modelo, X_ver)

    res = {
        "teste": {"n": int(len(y_teste)),
                  "macro_f1": f1_macro(y_teste, pred_teste),
                  "f1_por_classe": [float(v) for v in f1_por_classe(y_teste, pred_teste)]},
        "verificacao": {"n": int(len(y_ver)), "seed": b.seed + 1,
                        "macro_f1": f1_macro(y_ver, pred_ver),
                        "f1_por_classe": [float(v) for v in f1_por_classe(y_ver, pred_ver)],
                        "distribuicao_classes": [int((y_ver == k).sum()) for k in range(4)]},
    }
    for nome, r in res.items():
        por = ", ".join(f"P{k + 1}={v:.4f}" for k, v in enumerate(r["f1_por_classe"]))
        print(f"{nome:<12} n={r['n']:>5}  macro-F1={r['macro_f1']:.4f}  ({por})")

    with open(os.path.join(ARTEFATOS, "referencia_verificacao.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    with open(os.path.join(ARTEFATOS, "predicoes_referencia.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["y", "pred_referencia"])
        w.writerows((int(a), int(p)) for a, p in zip(y_ver, pred_ver))


if __name__ == "__main__":
    main()
