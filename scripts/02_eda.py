"""Análise exploratória (figuras em output/). Requer data/processed/base_bcb_mensal.csv.
Executar a partir da raiz do repositório: python scripts/02_eda.py"""

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # sem janela: as figuras são salvas em output/
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

from os import path
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 100

processed = Path("data/processed")
output = Path("output")
output.mkdir(parents=True, exist_ok=True)

# nomes -> papel no modelo, para rotular gráficos
papel = {
    "concessoes_total": "Y - Concessões de crédito, total",
    "inadimp_total": "X1 - Inadimplência de carteira, total",
    "inadimp_pj": "X2 - Inadimplência de carteira, PJ",
    "inadimp_pf": "Inadimplência, PF (var. auxiliar de checagem, não é preditora)",
    "inadimp_livres_pf": "X3 - Inadimplência recursos livres, PF",
    "inadimp_livres_pj": "X4 - Inadimplência recursos livres, PJ",
    "saldo_carteira_total": "X5 - Saldo da carteira (controle)"
}

Y = "concessoes_total"
preditoras = ["inadimp_total", "inadimp_pj", "inadimp_livres_pf", "inadimp_livres_pj"]
controle = "saldo_carteira_total"

df = pd.read_csv(processed / "base_bcb_mensal.csv", parse_dates=True, index_col="data")
df = df.asfreq("MS") # garante frequência mensal regular para as análises de série temporal

print(df.shape)
print(df.head())

df.info()

print("Valores faltantes por coluna: ")
print(df.isna().sum())

resumo = df.describe().T
resumo["cv (%)"] = 100 * resumo["std"] / resumo["mean"]
resumo["assimetria"] = df.skew()
resumo["curtose"] = df.kurt()
print(resumo.round(2))

fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)

axes[0].plot(df.index, df[Y], color="blue")
axes[0].set_title(papel[Y])
axes[0].set_ylabel("R$ milhões")

axes[1].plot(df.index, df[controle], color="green")
axes[1].set_ylabel(papel[controle])
axes[1].set_ylabel("R$ milhões")

for col in preditoras:
  axes[2].plot(df.index, df[col], label=col)
axes[2].set_title("Taxas de inadimplência (preditoras)")
axes[2].set_ylabel("% da carteira")
axes[2].legend(fontsize=8, ncol=2)

plt.tight_layout()
plt.savefig(output / "series_temporais.png")
plt.close("all")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

sns.histplot(df[Y], kde=True, ax=axes[0], color="blue")
axes[0].set_title(f"Y em nível (assimetria = {df[Y].skew():.2f})")

log_y = np.log(df[Y])
sns.histplot(log_y, kde=True, ax=axes[1], color="orange")
axes[1].set_title(f"log(Y) (assimetria = {log_y.skew():.2f})")

plt.tight_layout()
plt.savefig(output / "distribuicao_y.png")
plt.close("all")

print(f"Shapiro-Wilk Y em nível: estat={stats.shapiro(df[Y]).statistic:.3f}, p-value={stats.shapiro(df[Y]).pvalue:.4f}")
print(f"Shapiro-Wilk log(Y): estat={stats.shapiro(log_y).statistic:.3f}, p-value={stats.shapiro(log_y).pvalue:.4f}")

df_mes = df.copy()
df_mes["mes"] = df_mes.index.month

fig, ax = plt.subplots(figsize=(10, 4))
sns.boxplot(data=df_mes, x="mes", y=Y, ax=ax, color="blue")
ax.set_title("Concessões de crédito por mês do ano")
ax.set_xlabel("Mês")
ax.set_ylabel("R$ milhões")
plt.tight_layout()
plt.savefig(output / "boxplot_sazonalidade.png")
plt.close("all")

decomposicao = seasonal_decompose(np.log(df[Y]), model="additive", period=12)
fig = decomposicao.plot()
fig.set_size_inches(10, 4)
fig.suptitle("Decomposição sazonal de log(Y)", y=1.02)
plt.tight_layout()
plt.savefig(output / "decomposicao_sazonal.png")
plt.close("all")

colunas_analise = [Y, controle] + preditoras
corr_pearson = df[colunas_analise].corr(method="pearson")
corr_spearman = df[colunas_analise].corr(method="spearman")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.heatmap(corr_pearson, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=axes[0], vmin=-1, vmax=1)
axes[0].set_title("Correlações de Pearson")
sns.heatmap(corr_spearman, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=axes[1], vmin=-1, vmax=1)
axes[1].set_title("Correlações de Spearman")
plt.tight_layout()
plt.savefig(output / "correlacoes.png")
plt.close("all")

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, col in zip(axes.flat, preditoras):
  sns.regplot(data=df, x=col, y=Y, ax=ax, scatter_kws={"alpha": 0.5, "s":18}, line_kws={"color": "red"})
  r = df[col].corr(df[Y])
  ax.set_title(f"{col} (r={r:.2f})")
plt.tight_layout()
plt.savefig(output / "dispersao.png")
plt.close("all")

n_lags = 6
tabela_lags = pd.DataFrame(index=range(0, n_lags + 1), columns= preditoras, dtype=float)

for col in preditoras:
  for lag in range(0, n_lags + 1):
    tabela_lags.loc[lag, col] = df[Y].corr(df[col].shift(lag))

tabela_lags.index.name = "defasagem (meses)"
print(tabela_lags.round(3))

fig, ax = plt.subplots(figsize=(9, 4.5))
for col in preditoras:
  ax.plot(tabela_lags.index, tabela_lags[col], marker="o", label=col)
ax.axhline(0, color="grey", linewidth=0.8)
ax.set_xlabel("Defasagem da preditora (meses)")
ax.set_ylabel("Correlação de Pearson com Y")
ax.set_title("Correlação de Y com preditoras defasadas")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(output / "correlacao_defasagens.png")
plt.close("all")

fis, axes  = plt.subplots(1, 2, figsize=(11, 4))
plot_acf(np.log(df[Y]), lags=24, ax=axes[0])
axes[0].set_title("ACF de log(Y)")
plot_pacf(np.log(df[Y]), lags=24, ax=axes[1], method="ywm")
axes[1].set_title("PACF de log(Y)")
plt.tight_layout()
plt.savefig(output / "autocorrelacao_y.png")
plt.close("all")

def teste_adf(serie, nome):
  resultado = adfuller(serie.dropna())
  print(f"{nome}: estatística ADF = {resultado[0]:.3f}, p-valor = {resultado[1]:.4f}")
  for chave, valor in resultado[4].items():
    print(f"  valor crítico {chave}: {valor:.3f}")

teste_adf(df[Y], "Y em nível")
teste_adf(np.log(df[Y]), "log(Y)")

q1, q3 = df[Y].quantile([0.25, 0.75])
iqr = q3 - q1
limite_superior = q3 + 1.5 * iqr
limite_inferior = q1 - 1.5 * iqr

outliers = df.loc[(df[Y] < limite_inferior) | (df[Y] > limite_superior)]
print(f"Limites IQR: [{limite_inferior:,.0f}, {limite_superior:,.0f} - {len(outliers)} meses fora do intervalo]")
outliers
