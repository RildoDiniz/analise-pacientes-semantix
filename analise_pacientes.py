# Análise de Pacientes — Projeto Semantix (portfólio)
#
# > ⚠️ Dados fictícios de exemplo. A base data/patients_exemplo.csv foi
# > gerada artificialmente (seed 42, 300 linhas) apenas para demonstrar
# > esta análise. Não são pacientes reais de nenhuma empresa ou hospital.
#
# Pergunta de negócio: o que explica a satisfação dos pacientes — a idade,
# o serviço prestado ou a duração da estadia?
#
# O que o script faz:
#   1. Lê a base de exemplo e descreve os dados.
#   2. Pré-processa: datas, duração da estadia, codificação do serviço.
#   3. Reduz a dimensionalidade com PCA (2 componentes).
#   4. Agrupa os pacientes com K-Means (3 clusters).
#   5. Treina um Random Forest para prever a satisfação e avalia o modelo.
#   6. Salva os gráficos em graficos/ (PNG e SVG).
#
# Como rodar:
#   pip install -r requirements.txt
#   python analise_pacientes.py
#
# Baseado no exercício do curso de Python para Ciência de Dados da EBAC,
# adaptado para rodar como script puro (sem display() do IPython) e com
# caminhos relativos.

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "patients_exemplo.csv"
GRAFICOS_DIR = BASE_DIR / "graficos"
GRAFICOS_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# --- 1. Carregar dados ---
df = pd.read_csv(DATA_PATH)
print("Dimensões da base:", df.shape)
print("\nPrimeiras linhas:")
print(df.head())
print("\nEstatísticas descritivas:")
print(df.describe(include="all"))

# --- 2. Pré-processamento ---
df["arrival_date"] = pd.to_datetime(df["arrival_date"])
df["departure_date"] = pd.to_datetime(df["departure_date"])
df["stay_duration"] = (df["departure_date"] - df["arrival_date"]).dt.days

# "name" é só um identificador (Paciente_001, ...): não entra como feature.
# No exercício original ele era codificado, o que só adiciona ruído.
le_service = LabelEncoder()
df["service_encoded"] = le_service.fit_transform(df["service"])

df["satisfaction"] = df["satisfaction"].fillna(df["satisfaction"].median())

print("\nSatisfação média por serviço:")
print(df.groupby("service")["satisfaction"].agg(["mean", "median", "count"]).round(2))

# --- 3. Gráficos descritivos ---
plt.figure(figsize=(10, 5))
sns.histplot(df["age"], bins=20, kde=True, color="skyblue")
plt.title("Distribuição das idades dos pacientes")
plt.xlabel("Idade")
plt.ylabel("Quantidade")
plt.tight_layout()
plt.savefig(GRAFICOS_DIR / "histograma_idade.png", dpi=150)
plt.savefig(GRAFICOS_DIR / "histograma_idade.svg")
plt.close()

plt.figure(figsize=(12, 6))
sns.boxplot(x="service", y="satisfaction", data=df)
plt.title("Satisfação por serviço")
plt.xlabel("Serviço")
plt.ylabel("Satisfação (1-10)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(GRAFICOS_DIR / "satisfacao_por_servico.png", dpi=150)
plt.savefig(GRAFICOS_DIR / "satisfacao_por_servico.svg")
plt.close()

# --- 4. PCA para reduzir dimensionalidade ---
features = ["age", "stay_duration", "service_encoded"]
X = df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
df["pca1"] = X_pca[:, 0]
df["pca2"] = X_pca[:, 1]
print("\nVariância explicada pelo PCA:", np.round(pca.explained_variance_ratio_, 3))

# --- 5. K-Means Clustering ---
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(X_scaled)
print("\nTamanho dos clusters:")
print(df["cluster"].value_counts().sort_index())
print("\nPerfil dos clusters (médias):")
print(df.groupby("cluster")[["age", "stay_duration", "satisfaction"]].mean().round(2))

plt.figure(figsize=(10, 6))
sns.scatterplot(x="pca1", y="pca2", hue="cluster", data=df, palette="Set1")
plt.title("Clusters de pacientes (K-Means) no espaço PCA")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.tight_layout()
plt.savefig(GRAFICOS_DIR / "pca_clusters.png", dpi=150)
plt.savefig(GRAFICOS_DIR / "pca_clusters.svg")
plt.close()

# --- 6. Modelo de regressão (Random Forest) ---
y = df["satisfaction"]
X_model = df[["age", "stay_duration", "service_encoded"]]
X_train, X_test, y_train, y_test = train_test_split(
    X_model, y, test_size=0.3, random_state=42
)

rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
r2 = float(r2_score(y_test, y_pred))
print(f"\nRandom Forest — RMSE: {rmse:.2f}, R²: {r2:.2f}")

feat_importance = pd.DataFrame(
    {"Feature": X_model.columns, "Importance": rf.feature_importances_}
).sort_values(by="Importance", ascending=False)
print("\nImportância das features:")
print(feat_importance.round(3))

plt.figure(figsize=(8, 5))
sns.barplot(x="Importance", y="Feature", data=feat_importance, palette="viridis")
plt.title("Importância das features — Random Forest")
plt.tight_layout()
plt.savefig(GRAFICOS_DIR / "importancia_features.png", dpi=150)
plt.savefig(GRAFICOS_DIR / "importancia_features.svg")
plt.close()

print("\nGráficos salvos em:", GRAFICOS_DIR)
print("Concluído.")
