"""Modelagem (M1-M4), validação cruzada temporal, diagnóstico e avaliação fora da amostra.
Tabelas e figuras em output/. Executar a partir da raiz: python scripts/03_modelagem.py"""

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

import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error

df_mod = df.copy()
df_mod["t"] = np.arange(len(df_mod))                       # índice de tempo (tendência linear)
df_mod["mes"] = df_mod.index.month
df_mod["saldo_tri"] = df_mod["saldo_carteira_total"] / 1e6  # saldo em R$ trilhões (R$ milhões / 1e6): coeficiente legível

SAZ = " + C(mes)"   # dummies de mês; use SAZ = "" para reproduzir o modelo sem sazonalidade

formulas = {
    "M1_gama_agregada": "concessoes_total ~ t + inadimp_total + saldo_tri" + SAZ,
    "M2_gama_desagregada": "concessoes_total ~ t + inadimp_pj + inadimp_livres_pf + inadimp_livres_pj + saldo_tri" + SAZ,
    "M3_normal_log_benchmark": "np.log(concessoes_total) ~ t + inadimp_total + saldo_tri" + SAZ,
    "M4_gama_defasagem": "concessoes_total ~ t + inadimp_livres_pj_lag6 + saldo_tri" + SAZ,
}

n_test = 24   # ~2 anos (~13% da amostra), reservados como holdout temporal final
treino = df_mod.iloc[:-n_test].copy()
teste = df_mod.iloc[-n_test:].copy()

print(f"Treino: {treino.index.min():%Y-%m} a {treino.index.max():%Y-%m} ({len(treino)} obs.)")
print(f"Teste : {teste.index.min():%Y-%m} a {teste.index.max():%Y-%m} ({len(teste)} obs.)")

modelos = {}
familia_gama = sm.families.Gamma(link=sm.families.links.Log())

modelos["M1_gama_agregada"] = smf.glm(formula=formulas["M1_gama_agregada"], data=treino, family=familia_gama).fit()
modelos["M2_gama_desagregada"] = smf.glm(formula=formulas["M2_gama_desagregada"], data=treino, family=familia_gama).fit()
modelos["M3_normal_log_benchmark"] = smf.ols(formula=formulas["M3_normal_log_benchmark"], data=treino).fit()

# M4: sensibilidade com a preditora mais promissora na análise de defasagens (inadimp_livres_pj, lag 6)
treino_lag = treino.copy()
treino_lag["inadimp_livres_pj_lag6"] = df_mod["inadimp_livres_pj"].shift(6).reindex(treino_lag.index)
treino_lag = treino_lag.dropna()   # perde 6 observações: a amostra de M4 é menor que a dos demais

modelos["M4_gama_defasagem"] = smf.glm(formula=formulas["M4_gama_defasagem"], data=treino_lag, family=familia_gama).fit()

for nome, m in modelos.items():
    print(f"{nome:28s} n={int(m.nobs):3d}   AIC={m.aic:10.1f}   log-verossimilhança={m.llf:10.1f}")

def tabela_aic_bic(modelos_dict):
    linhas = []
    for nome, m in modelos_dict.items():
        k = m.df_model + 1  # inclui o intercepto
        n = m.nobs
        bic = -2 * m.llf + np.log(n) * k
        linhas.append({"modelo": nome, "n": int(n), "k (parâmetros)": int(k), "AIC": m.aic,
                        "BIC": bic, "log-verossimilhança": m.llf})
    return pd.DataFrame(linhas).set_index("modelo").round(2)

# AIC/BIC só são comparáveis entre modelos (i) da mesma família/escala de Y e (ii) ajustados na MESMA amostra.
# M3 (Normal sobre log) está em outra escala e fica fora. M4 perde 6 observações pela defasagem, então
# M1, M2 e M4 são reajustados aqui na amostra comum (treino_lag) apenas para esta tabela.
modelos_aic = {
    nome: smf.glm(formula=formulas[nome], data=treino_lag, family=familia_gama).fit()
    for nome in ["M1_gama_agregada", "M2_gama_desagregada", "M4_gama_defasagem"]
}
tabela_criterios = tabela_aic_bic(modelos_aic)
print(tabela_criterios.sort_values("AIC"))

def rmse(y, yhat):
    return np.sqrt(mean_squared_error(y, yhat))

especificacoes = {
    "M1_gama_agregada": (formulas["M1_gama_agregada"], "gama"),
    "M2_gama_desagregada": (formulas["M2_gama_desagregada"], "gama"),
    "M3_normal_log_benchmark": (formulas["M3_normal_log_benchmark"], "normal_log"),
}

tscv = TimeSeriesSplit(n_splits=5)
resultados_cv = {nome: [] for nome in especificacoes}

for nome, (formula, tipo) in especificacoes.items():
    for idx_treino, idx_valid in tscv.split(treino):
        base_treino = treino.iloc[idx_treino]
        base_valid = treino.iloc[idx_valid]
        obs = base_valid["concessoes_total"]
        if tipo == "gama":
            ajuste = smf.glm(formula=formula, data=base_treino,
                              family=sm.families.Gamma(link=sm.families.links.Log())).fit()
            pred = ajuste.predict(base_valid)
        else:
            ajuste = smf.ols(formula=formula, data=base_treino).fit()
            pred_log = ajuste.predict(base_valid)
            sigma2 = ajuste.mse_resid
            pred = np.exp(pred_log + sigma2 / 2)  # correção de viés da retransformação lognormal
        resultados_cv[nome].append(rmse(obs, pred))

tabela_cv = pd.DataFrame(resultados_cv)
tabela_cv.index.name = "fold"
tabela_cv.loc["média"] = tabela_cv.mean()
print(tabela_cv.round(1))

melhor_modelo = tabela_cv.loc["média"].idxmin()
print(f"Especificação com menor RMSE médio em validação cruzada: {melhor_modelo}")

modelo_final = modelos[melhor_modelo] if melhor_modelo in modelos else modelos["M1_gama_agregada"]

def extrair_residuos(modelo):
    if hasattr(modelo, "resid_deviance"):
        return modelo.resid_deviance, modelo.resid_pearson, modelo.fittedvalues
    else:  # modelo OLS (benchmark Normal sobre log(Y))
        resid = modelo.resid
        return resid, resid / np.std(resid), modelo.fittedvalues

resid_dev, resid_pear, ajustados = extrair_residuos(modelo_final)

fig, axes = plt.subplots(2, 2, figsize=(11, 8))

axes[0, 0].scatter(ajustados, resid_dev, alpha=0.7)
axes[0, 0].axhline(0, color="grey", linewidth=0.8)
axes[0, 0].set_xlabel("Valores ajustados")
axes[0, 0].set_ylabel("Resíduo de deviance")
axes[0, 0].set_title("Resíduos x ajustados")

stats.probplot(resid_dev, dist="norm", plot=axes[0, 1])
axes[0, 1].set_title("QQ-plot dos resíduos")

plot_acf(resid_dev, lags=24, ax=axes[1, 0])
axes[1, 0].set_title("ACF dos resíduos")

axes[1, 1].plot(range(len(resid_pear)), resid_pear, marker="o", markersize=3, linewidth=0.8)
axes[1, 1].axhline(0, color="grey", linewidth=0.8)
axes[1, 1].set_xlabel("Ordem temporal (treino)")
axes[1, 1].set_ylabel("Resíduo de Pearson")
axes[1, 1].set_title("Resíduos ao longo do tempo")

plt.tight_layout()
plt.savefig(output / "diagnostico_residuos.png")
plt.close("all")

dispersao_pearson = (resid_pear ** 2).sum() / modelo_final.df_resid
print(f"Modelo selecionado: {melhor_modelo}")
print(f"Dispersão estimada (Pearson χ²/g.l.): {dispersao_pearson:.3f}")

influencia = modelo_final.get_influence()
alavancagem = influencia.hat_matrix_diag
cooks_d = influencia.cooks_distance[0]

limite_alavancagem = 2 * (modelo_final.df_model + 1) / modelo_final.nobs
limite_cook = 4 / modelo_final.nobs

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

axes[0].stem(range(len(alavancagem)), alavancagem, markerfmt=",")
axes[0].axhline(limite_alavancagem, color="red", linestyle="--", label=f"limite ≈ {limite_alavancagem:.3f}")
axes[0].set_title("Alavancagem (hat values)")
axes[0].set_xlabel("Observação (ordem temporal)")
axes[0].legend()

axes[1].stem(range(len(cooks_d)), cooks_d, markerfmt=",")
axes[1].axhline(limite_cook, color="red", linestyle="--", label=f"limite ≈ {limite_cook:.3f}")
axes[1].set_title("Distância de Cook")
axes[1].set_xlabel("Observação (ordem temporal)")
axes[1].legend()

plt.tight_layout()
plt.savefig(output / "influencia_alavancagem.png")
plt.close("all")

idx_influentes = np.where((cooks_d > limite_cook) | (alavancagem > limite_alavancagem))[0]
meses_influentes = treino.index[idx_influentes] if melhor_modelo != "M4_gama_defasagem" else treino_lag.index[idx_influentes]
print(f"{len(meses_influentes)} mês(es) acima do limite de referência de alavancagem/Cook's D:")
print(list(meses_influentes))

tabela_param = pd.DataFrame({
    "coeficiente": modelo_final.params,
    "erro padrão": modelo_final.bse,
    "p-valor": modelo_final.pvalues,
})
ic = modelo_final.conf_int()
ic.columns = ["IC 2.5%", "IC 97.5%"]
tabela_param = tabela_param.join(ic)

tabela_param["efeito multiplicativo exp(β)"] = np.exp(tabela_param["coeficiente"])
tabela_param["efeito (%) na média de Y"] = 100 * (tabela_param["efeito multiplicativo exp(β)"] - 1)

print(tabela_param.round(4))

def avaliar_holdout(modelo, dados_teste, tipo, sigma2=None):
    obs = dados_teste["concessoes_total"]
    if tipo == "gama":
        pred = modelo.predict(dados_teste)
    else:
        pred_log = modelo.predict(dados_teste)
        pred = np.exp(pred_log + sigma2 / 2)
    return {
        "RMSE": np.sqrt(mean_squared_error(obs, pred)),
        "MAE": mean_absolute_error(obs, pred),
        "erro percentual médio absoluto (%)": float(np.mean(np.abs((obs - pred) / obs)) * 100),
    }

teste_lag = teste.copy()
teste_lag["inadimp_livres_pj_lag6"] = df_mod["inadimp_livres_pj"].shift(6).reindex(teste_lag.index)
teste_lag = teste_lag.dropna()

metricas_holdout = {
    "M1_gama_agregada": avaliar_holdout(modelos["M1_gama_agregada"], teste, "gama"),
    "M2_gama_desagregada": avaliar_holdout(modelos["M2_gama_desagregada"], teste, "gama"),
    "M3_normal_log_benchmark": avaliar_holdout(
        modelos["M3_normal_log_benchmark"], teste, "normal_log",
        sigma2=modelos["M3_normal_log_benchmark"].mse_resid,
    ),
    "M4_gama_defasagem": avaliar_holdout(modelos["M4_gama_defasagem"], teste_lag, "gama"),
}

tabela_holdout = pd.DataFrame(metricas_holdout).T
print(tabela_holdout.round(2))

def rmse_insample(modelo, dados, tipo):
    obs = dados["concessoes_total"]
    if tipo == "gama":
        pred = modelo.fittedvalues
    else:
        pred = np.exp(modelo.fittedvalues + modelo.mse_resid / 2)
    return np.sqrt(mean_squared_error(obs, pred))

comparacao_vies_variancia = pd.DataFrame({
    "RMSE treino (ajuste)": {
        "M1_gama_agregada": rmse_insample(modelos["M1_gama_agregada"], treino, "gama"),
        "M2_gama_desagregada": rmse_insample(modelos["M2_gama_desagregada"], treino, "gama"),
        "M3_normal_log_benchmark": rmse_insample(modelos["M3_normal_log_benchmark"], treino, "normal_log"),
        "M4_gama_defasagem": rmse_insample(modelos["M4_gama_defasagem"], treino_lag, "gama"),
    },
    "RMSE teste (holdout)": tabela_holdout["RMSE"],
})
comparacao_vies_variancia["gap (teste - treino)"] = (
    comparacao_vies_variancia["RMSE teste (holdout)"] - comparacao_vies_variancia["RMSE treino (ajuste)"]
)
print(comparacao_vies_variancia.round(1))

# ---- salva as tabelas usadas no artigo em output/
for _nome in ["tabela_criterios", "tabela_cv", "tabela_param", "tabela_holdout", "comparacao_vies_variancia"]:
    if _nome in globals():
        _obj = globals()[_nome]
        if hasattr(_obj, "to_csv"):
            _obj.to_csv(output / f"{_nome}.csv")
print("Tabelas salvas em output/.")
