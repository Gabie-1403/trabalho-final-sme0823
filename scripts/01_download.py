"""
01_download.py
Baixa as series do SGS/Banco Central usadas no trabalho final (SME0823).

Autora: Gabriele Fernandes
"""
import requests
import pandas as pd

SERIES = {
    "concessoes_credito_total": 20631,   # variavel resposta (Y)
    "inadimplencia_total": 21082,        # preditora X1
    "inadimplencia_pj": 21083,           # preditora X2
    "inadimplencia_pf_livre": 21112,     # preditora X3
    "inadimplencia_pj_livre": 21113,     # preditora X4
    "saldo_carteira_total": 20539,       # variavel auxiliar/controle
}

def baixar_serie(codigo, data_inicial="01/03/2011", data_final=None):
    url = f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo}/dados"
    params = {"formato": "json", "dataInicial": data_inicial}
    if data_final:
        params["dataFinal"] = data_final
    resp = requests.get(url, params=params)
    resp.raise_for_status()
    df = pd.DataFrame(resp.json())
    df["data"] = pd.to_datetime(df["data"], format="%d/%m/%Y")
    df["valor"] = df["valor"].astype(float)
    return df

if __name__ == "__main__":
    for nome, codigo in SERIES.items():
        df = baixar_serie(codigo)
        caminho = f"data/raw/{nome}.csv"
        df.to_csv(caminho, index=False)
        print(f"Salvo: {caminho} ({len(df)} linhas)")
