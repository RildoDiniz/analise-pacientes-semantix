# Análise de Pacientes — Projeto Semantix

> ⚠️ **Dados fictícios de exemplo.** A base `data/patients_exemplo.csv` foi
> gerada artificialmente (seed 42, 300 linhas) apenas para demonstrar esta
> análise. **Não são pacientes reais de nenhuma empresa ou hospital** e
> nenhum resultado aqui descreve pacientes de verdade.

## Pergunta de negócio

O que explica a satisfação dos pacientes — a idade, o serviço prestado
ou a duração da estadia? E dá para prever a satisfação a partir desses
dados?

## O que foi feito

- Leitura e descrição da base de exemplo com pandas.
- Pré-processamento: conversão das datas, cálculo da duração da estadia
  e codificação do serviço.
- Redução de dimensionalidade com PCA (2 componentes).
- Agrupamento dos pacientes com K-Means (3 clusters).
- Regressão com Random Forest para prever a satisfação, com avaliação
  em base de teste (30% dos dados).

## Como rodar

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python analise_pacientes.py
```

Os gráficos são salvos em `graficos/` em PNG e SVG.

## Dados

- Arquivo: `data/patients_exemplo.csv` — 300 linhas, dados fictícios.
- Colunas:
  - `name` — identificador do paciente (`Paciente_001`...), não usado como
    variável do modelo.
  - `age` — idade em anos (18 a 90).
  - `service` — serviço: Cardiologia (97), Clínica Geral (75),
    Ortopedia (67) ou Pediatria (61).
  - `arrival_date` / `departure_date` — datas de entrada e saída em 2025.
  - `satisfaction` — satisfação de 1 a 10.
- Duração da estadia (calculada): média de 4,9 dias, mediana de 5 dias,
  variando de 1 a 12 dias.

## Resultados (calculados da base de exemplo)

- **Idade:** média de 48,0 anos e mediana de 49 anos.
- **Satisfação:** média de 5,70 e mediana de 6, variando de 2 a 10.
- **Satisfação média por serviço:** Pediatria 6,95; Clínica Geral 6,00;
  Cardiologia 5,34; Ortopedia 4,76.
- **Correlações:** duração da estadia x satisfação: -0,327 (estadias mais
  longas tendem a ter satisfação menor); idade x satisfação: 0,085
  (praticamente nula).
- **PCA:** os 2 primeiros componentes explicam 71,0% da variância
  (PC1 37,7% e PC2 33,3%).

### Distribuição das idades

![Distribuição das idades](graficos/histograma_idade.svg)

### Satisfação por serviço

![Satisfação por serviço](graficos/satisfacao_por_servico.svg)

### Clusters de pacientes (K-Means, 3 clusters, no espaço PCA)

| Cluster | Pacientes | Idade média | Estadia média (dias) | Satisfação média |
|--------:|----------:|------------:|---------------------:|-----------------:|
| 0 | 75 | 59,2 | 7,3 | 5,29 |
| 1 | 138 | 45,3 | 4,1 | 5,75 |
| 2 | 87 | 42,8 | 4,2 | 5,99 |

O cluster 0 reúne pacientes mais velhos, com estadias mais longas e a
menor satisfação média.

![Clusters de pacientes](graficos/pca_clusters.svg)

### Previsão da satisfação (Random Forest)

Treino com 70% dos dados e teste com 30% (random_state 42,
200 árvores):

- **RMSE: 1,16** (erro médio de 1,16 ponto na escala de 1 a 10)
- **R²: 0,29** — o modelo explica 29% da variação da satisfação

Importância das features: idade 0,378; serviço 0,350; duração da
estadia 0,272.

![Importância das features](graficos/importancia_features.svg)

## Conclusão

Nos dados de exemplo, a satisfação está mais ligada ao serviço e à
duração da estadia do que à idade: Pediatria tem a maior satisfação
média (6,95) e Ortopedia a menor (4,76), e estadias mais longas tendem
a ter satisfação menor (correlação -0,327). O Random Forest prevê a
satisfação com erro médio de 1,16 ponto e explica 29% da variação —
um resultado modesto, coerente com uma base pequena de 300 linhas.
Como a base é fictícia, essa conclusão vale para este exemplo — com
dados reais, o mesmo roteiro poderia ser aplicado para verificar se o
padrão se mantém.

## Tecnologias

Python, pandas, NumPy, matplotlib, seaborn, scikit-learn
(PCA, K-Means, Random Forest) e plotly.
