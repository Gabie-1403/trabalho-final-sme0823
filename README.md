# Volume de crédito e inadimplência no SFN: MLG Gama com dados do BCB

Trabalho final de **SME0823 — Modelos de Regressão e Aprendizado Supervisionado II** (ICMC-USP, 2º sem. 2026, Prof. Vicente G. Cancho).
Autora: Gabriele Fernandes.

**Pergunta.** Em que medida a inadimplência da carteira de crédito está associada ao volume mensal de concessões de crédito do Sistema Financeiro Nacional (SFN)?
**Método.** Modelos Lineares Generalizados (Gama, ligação log) com tendência, dummies de mês e saldo da carteira, comparados a um modelo Normal sobre log(Y); seleção por AIC/BIC e validação cruzada temporal, com holdout de 24 meses.

## Conteúdo do repositório

| Caminho | O que é |
|---|---|
| `relatorio_final_sme0823.pdf` | Artigo final (PDF) |
| `artigo/` | Fonte LaTeX do artigo (`main.tex`, `textos/`, `imagens/`, `minhas_referencias.bib`); compilar `main.tex` no Overleaf ou com `pdflatex` + `bibtex` |
| `trabalho_final_sme0823.ipynb` | Notebook com toda a análise (coleta, EDA, modelagem), já executado |
| `scripts/00_sessao.py` | Registra as versões do Python e dos pacotes |
| `scripts/01_coleta.py` | Baixa as séries do SGS/BCB e monta a base mensal |
| `scripts/02_eda.py` | Análise exploratória (figuras em `output/`) |
| `scripts/03_modelagem.py` | Modelos M1–M4, validação cruzada, diagnósticos e avaliação fora da amostra (figuras e tabelas em `output/`) |
| `data/raw/`, `data/processed/` | Criadas pela coleta: séries brutas (uma por CSV) e base unida (`base_bcb_mensal.csv`, 184 linhas × 7 colunas) |
| `output/` | Figuras (`.png`) e tabelas (`.csv`) geradas |
| `requirements.txt` | Pacotes necessários |

## Origem dos dados

Séries mensais do Sistema Gerenciador de Séries Temporais (SGS) do Banco Central do Brasil, obtidas pela API pública (`https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo}/dados`), de mar/2011 a jun/2026. Dados abertos, sem autenticação. É preciso ter internet na etapa de coleta.

| Código SGS | Variável | Descrição |
|---|---|---|
| 20631 | `concessoes_total` | Concessões de crédito, total (R$ milhões), **resposta Y** |
| 21082 | `inadimp_total` | Inadimplência da carteira, total (%) |
| 21083 | `inadimp_pj` | Inadimplência da carteira, PJ (%) |
| 21112 | `inadimp_livres_pf` | Inadimplência, recursos livres, PF (%) |
| 21113 | `inadimp_livres_pj` | Inadimplência, recursos livres, PJ (%) |
| 20539 | `saldo_carteira_total` | Saldo da carteira de crédito, total (R$ milhões), controle |
| 21084 | `inadimp_pf` | Inadimplência da carteira, PF (%): baixada como checagem, **não usada nos modelos** |

## Como reproduzir

Requer Python 3.10 ou superior (a análise foi executada com Python 3.13; versões exatas em `requirements.txt` e `output/sessao_computacional.txt`). A partir da raiz do repositório:

```bash
pip install -r requirements.txt
python scripts/00_sessao.py      # registra versões em output/sessao_computacional.txt
python scripts/01_coleta.py      # cria data/raw/ e data/processed/base_bcb_mensal.csv
python scripts/02_eda.py         # figuras da EDA em output/
python scripts/03_modelagem.py   # tabelas (.csv) e figuras de modelagem em output/
```

A ordem importa: cada script usa a saída do anterior. Alternativa: abrir `trabalho_final_sme0823.ipynb` no Google Colab ou Jupyter e executar todas as células, na ordem.

**Onde cada resultado do artigo é gerado**

| No artigo | Gerado por | Arquivo em `output/` |
|---|---|---|
| Tabela 3 (descritivas) | `02_eda.py` | impressa no terminal (também no notebook) |
| Figuras 1 a 6 | `02_eda.py` | `series_temporais.png`, `distribuicao_y.png`, `decomposicao_sazonal.png`, `correlacoes.png`, `correlacao_defasagens.png`, `autocorrelacao_y.png` |
| Tabela 4 (AIC/BIC) | `03_modelagem.py` | `tabela_criterios.csv` |
| Tabela 5 (validação cruzada) | `03_modelagem.py` | `tabela_cv.csv` |
| Tabela 6 e Apêndice B (coeficientes do M2) | `03_modelagem.py` | `tabela_param.csv` |
| Figuras 7 e 8 (diagnósticos) | `03_modelagem.py` | `diagnostico_residuos.png`, `influencia_alavancagem.png` |
| Tabela 7 (holdout e gap) | `03_modelagem.py` | `tabela_holdout.csv`, `comparacao_vies_variancia.csv` |

A Tabela 8 do artigo (sem e com sazonalidade) usa a mesma modelagem com `SAZ = ""` (sem dummies de mês) e `SAZ = " + C(mes)"` (com), definido na seção 12 do notebook e em `scripts/03_modelagem.py`.

## Observações

- Os modelos são estimados só no treino (primeiros 160 meses); os últimos 24 meses (jul/2024 a jun/2026) são o holdout e não participam da seleção.
- Os dados do SGS podem ser revisados pelo BCB. Uma nova coleta pode diferir ligeiramente dos números do artigo.
- Os resultados indicam associação, não causalidade. Há autocorrelação residual de curto prazo, então erros-padrão e intervalos de confiança são provavelmente otimistas (ver Seção 4.4 do artigo).
- Uso de IA: declarado no Apêndice D do artigo.
