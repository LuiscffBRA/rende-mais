# 🎨 Rende+ — Inteligência Preditiva de Estoque & Recompra

> *"A tinta rende na parede, o seu caixa rende na loja."*  
> **Projeto Final — Machine Learning (Individual — Luis Carlos · EAJ / UFRN)**  
> - **Disciplina / Entrega:** `Machine Learning — Apresentação Projeto Final (Regressão)`

Inspirado no caso **Leroy Merlin + RELEX** (*Época Negócios*, maio/2024 — algoritmo em Python de ~R$ 300/mês que economizou **R$ 121 milhões em 3 meses** equilibrando ruptura, sobrestoque e lote mínimo via *Trigger Level*), o **Rende+** democratiza essa inteligência para **lojas independentes de tintas e materiais de construção (PMEs)**.

---

## Como Executar (1 Clique)

### 1. Modo Standalone Local (zero Docker obrigatório — ideal para a demo!)
```powershell
cd "c:\Users\Luis\Desktop\Ciencia de dados\rende-mais"
.\.venv\Scripts\streamlit.exe run app\Home.py --server.port 8501
```
Abra `http://localhost:8501`.

### 2. Reproduzir TODO o pipeline do zero (Ingestão → `dbt` → ML → Testes Estatísticos → ROI → Slides → `pytest`)
```powershell
.\run_all.ps1 -LaunchApp
```

### 3. Google Colab 100% Autônomo
Suba `colab/RendeMais_Colab_Completo.ipynb` no [Google Colab](https://colab.research.google.com/) e clique em **Executar tudo** (baixa as bases reais diretamente sem login nem Docker).

### 4. Stack Docker Modular *(opcional — abra o Docker Desktop antes)*
```powershell
# Camada Core (MinIO S3 Medalhao + Postgres + MLflow UI :5000)
docker compose --profile core up -d

# Camada Extras (InfluxDB :8086 + Qdrant :6333 + Neo4j :7474 + Elasticsearch :9200)
docker compose --profile core --profile extras up -d

# Camada Enterprise (Airflow :8081 + Superset :8088)
docker compose --profile enterprise up -d

# SchemaSpy HTML completo no Postgres
docker compose --profile schemaspy up

# Governanca OpenMetadata (opcional, ~6 GB RAM)
docker compose --profile governance up -d
```

### 5. Abrir a UI do MLflow localmente (mesmo sem Docker!)
```powershell
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000
```

---

## Principais Entregáveis

| Artefato | Caminho |
| :--- | :--- |
| **App Streamlit (8 páginas)** | `app/Home.py` + `app/pages/` |
| **Notebook Google Colab** | `colab/RendeMais_Colab_Completo.ipynb` |
| **Apresentação Unificada (18 slides)** | `presentation/Apresentacao_RendeMais.pptx` |
| **Roteiro de Fala Individual** | `presentation/ROTEIRO_APRESENTACAO.md` |
| **Template CSV p/ Loja de Tintas Real** | `data/pilot_paint_store/TEMPLATE_EXPORTACAO_ERP_LOJA.csv` |
| **Lista de Compras Semanal (Excel)** | `docs/powerbi_export/lista_compras_semanal_tintas.xlsx` |
| **Diagrama ER (SchemaSpy)** | `docs/schemaspy/index.html` e `er_diagram.png` |
| **DAG Semanal Apache Airflow** | `airflow/dags/weekly_trigger_retrain.py` |
| **Plano Comercial SaaS** | `docs/PLANO_COMERCIAL_LOJA_TINTAS.md` |
| **Testes Automatizados (`pytest`)** | `tests/test_rendemais.py` |

---

## Transparência sobre Dados
* **Base científica principal (100% REAL):** `Olist Brazilian E-Commerce` + `Open-Meteo Archive` (clima real de 13 UFs) + `Banco Central SGS` (`INCC-DI 192`, `IPCA 433`, `Selic 4189`).
* **Base piloto de Loja de Tintas (explicitamente rotulada como SIMULADA):** 60 SKUs realistas de tintas/impermeabilizantes/acessórios calibrados com **clima REAL de Natal/RN (2024–2026)** e **séries REAIS do BCB**, pronta para ser substituída pela exportação real do ERP da loja via aba **Importar CSV Real**.
