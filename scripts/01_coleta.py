"""Coleta das séries do SGS/BCB e montagem da base mensal (data/raw, data/processed).
Executar a partir da raiz do repositório: python scripts/01_coleta.py"""

import time
from pathlib import Path

import pandas as pd
import requests

SERIES = {
    20631: "concessoes_total",          # Y  - Concessões de crédito, total (R$ milhões)
    21082: "inadimp_total",             # X1 - Inadimplência da carteira, total (%)
    21083: "inadimp_pj",                # X2 - Inadimplência da carteira, PJ (%)
    21084: "inadimp_pf",                # auxiliar de checagem - Inadimplência da carteira, PF (%); não entra nos modelos
    21112: "inadimp_livres_pf",         # X3 - Inadimplência, recursos livres, PF (%)
    21113: "inadimp_livres_pj",         # X4 - Inadimplência, recursos livres, PJ (%)
    20539: "saldo_carteira_total",      # X5 - Saldo da carteira de crédito, total (R$ milhões; controle)
}

data_inicial = "01/03/2011"
data_final = "30/06/2026"

raw = Path("data/raw")
processed = Path("data/processed")
raw.mkdir(parents=True, exist_ok=True)
processed.mkdir(parents=True, exist_ok=True)

def baixar_serie(codigo, inicio, fim, janela_anos=9, tentativas=3):
  """Baixar uma série do SGS em janelas de 'janela_anos anos e devolve uma pd.Series indexada por data"""
  ini = pd.to_datetime(inicio, dayfirst=True)
  end = pd.to_datetime(fim, dayfirst=True)
  partes = []

  while ini <= end:
    fim_janela = min(ini + pd.DateOffset(years=janela_anos) - pd.Timedelta(days=1), end)
    url = f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo}/dados"
    params = {
        "formato": "json",
        "dataInicial": ini.strftime("%d/%m/%Y"),
        "dataFinal": fim_janela.strftime("%d/%m/%Y")
    }
    for t in range(tentativas):
      resp = requests.get(url, params=params, timeout=30)
      if resp.status_code == 200:
        break
      time.sleep(2*(t + 1))
    resp.raise_for_status()

    dados = resp.json()
    if dados:
      partes.append(pd.DataFrame(dados))
    ini = fim_janela + pd.Timedelta(days=1)

  df = pd.concat(partes, ignore_index=True)
  df["data"] = pd.to_datetime(df["data"], format="%d/%m/%Y")
  df["valor"] = pd.to_numeric(df["valor"], errors="coerce")
  return df.drop_duplicates("data").set_index("data")["valor"].sort_index()

series = {}
for codigo, nome in SERIES.items():
  s = baixar_serie(codigo, data_inicial, data_final)
  s.name = nome
  s.to_csv(raw / f"sgs_{codigo}_{nome}.csv", header=True)    # bruto, uma série por arquivo
  series[nome] = s
  print(f"{codigo} {nome:22s} {s.index.min():%Y-%m-%d} ({len(s)} obs.)")

df = pd.concat(series.values(), axis=1)
df.index.name = "data"

print(df.shape)
print(df.head())

print("Valores faltantes por coluna: ")
print(df.isna().sum(), "\n")

# meses faltando no índice?
esperado = pd.date_range(df.index.min(), df.index.max(), freq="MS")
print("Meses ausentes no índice: ", list(esperado.difference(df.index)))

df.describe().T

df_final = df.dropna()  # período com dados simultâneos para todas as séries
df_final.to_csv(processed /"base_bcb_mensal.csv")
print(df_final.shape, df_final.index.min().date(), "→", df_final.index.max().date())
