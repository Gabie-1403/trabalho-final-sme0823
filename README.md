# Trabalho Final — SME0823 (Modelos de Regressão e Aprendizado Supervisionado II)

**Autora:** Gabriele Fernandes
**Disciplina:** SME0823, Prof. Vicente G. Cancho — ICMC/USP
**Tema:** Modelagem do volume de concessões de crédito em função da inadimplência no Sistema Financeiro Nacional, via Modelos Lineares Generalizados (MLG).

## Fonte dos dados
Banco Central do Brasil — Sistema Gerenciador de Séries Temporais (SGS)
https://www3.bcb.gov.br/sgspub — API: https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo}/dados

## Séries utilizadas
| Código | Série | Papel |
|---|---|---|
| 20631 | Concessões de crédito – Total | Resposta (Y) |
| 21082 | Inadimplência – Total | Preditora (X1) |
| 21083 | Inadimplência – Pessoas Jurídicas | Preditora (X2) |
| 21112 | Inadimplência – recursos livres PF | Preditora (X3) |
| 21113 | Inadimplência – recursos livres PJ | Preditora (X4) |
| 20539 | Saldo da carteira de crédito – Total | Variável auxiliar |

## Estrutura do repositório
```
data/
  raw/          # dados originais baixados do BCB (nao modificar)
  processed/    # dados tratados
scripts/
  01_download.py
output/
  figuras/
  tabelas/
requirements.txt
```

## Como reproduzir
```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/01_download.py
```
