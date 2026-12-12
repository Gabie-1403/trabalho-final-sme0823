"""Registra a versão do Python e dos pacotes usados em output/sessao_computacional.txt."""
import platform, sys
from importlib import metadata
from pathlib import Path

pacotes = ["pandas", "numpy", "scipy", "statsmodels", "scikit-learn", "matplotlib", "seaborn", "requests"]
linhas = [f"Python {sys.version.split()[0]} ({platform.platform()})"]
for p in pacotes:
    try:
        linhas.append(f"{p}=={metadata.version(p)}")
    except metadata.PackageNotFoundError:
        linhas.append(f"{p}: não instalado")
Path("output").mkdir(exist_ok=True)
Path("output/sessao_computacional.txt").write_text("\n".join(linhas) + "\n", encoding="utf-8")
print("\n".join(linhas))
