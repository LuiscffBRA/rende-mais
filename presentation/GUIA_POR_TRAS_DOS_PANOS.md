# Manual de Domínio Total — O Que Está Por Trás do **Rende+** (App + Slides)

> Leia este guia uma vez antes de apresentar. Ele explica **em português simples**, sem enrolação, **qual código, qual dado e qual conta matemática rodam por trás de cada tela do App e de cada um dos 18 slides**.

---

## PARTE 1 — Por Trás de Cada Tela do App Streamlit (`http://localhost:8501`)

### 🏠 Tela 0 — `Home` (`app/Home.py`)
* **De onde vêm os números:** lê os JSONs gerados pelo pipeline em `artifacts/metrics/` (`regression_summary.json`, `statistical_tests_report.json`, `roi_backtest_report.json`, `weekly_order_summary_pilot.json`, `shap_summary.json`). **Nada é inventado na tela.**
* **Os 5 KPIs do topo:**
  1. `Lasso (L1)` (`R² CV = 0,837`): vencedor nos 10 folds temporais na base real Olist.
  2. `16,5%` (`IC95%: 14,7%–18,1%`): redução de compras no hold-out real (10 semanas finais **que o modelo nunca viu no treino**), comparando *Rende+* contra a *Regra Fixa Manual*.
  3. `16,6%` (`R$ 393.034,40`): economia simulada em **3 meses (12 semanas)** no catálogo demonstrativo da loja de tintas.
  4. `Fill Rate 97,9%` (`OSA 94,6%`): **97,9%** de todas as unidades pedidas pelos clientes foram atendidas na hora (praticamente zero falta!).
  5. `2.500` stress-tests (`0 violações MOQ`): provamos que o motor **nunca** recomenda número negativo nem quebra o lote mínimo/caixa fechada.
* **O gráfico de barras (*Comparativo Financeiro*):**
  * **Por trás:** o script `src/optimization/roi_backtest.py` simula **semana a semana** a operação real de uma loja: todas as 3 políticas começam com o **mesmo estoque inicial** (`2 semanas` de cobertura), recebem a mesma demanda real do hold-out, sofrem o mesmo `lead time` de entrega e o mesmo `MOQ`:
    * *Regra Fixa (Manual):* média móvel 4s + margem fixa de 25%–30% (como a maioria dos ERPs/planilhas faz).
    * *Baseline Leroy (Set A):* nosso motor `Trigger Level`, mas usando a previsão só com as 22 features públicas.
    * *Rende+ Full (Set B + Trigger):* previsão com as 66 features + **erro condicional dos quantis `[P10, P90]`** + `Newsvendor + MOQ`.
* **Resumo da Semana (`41 COMPRAR` · `19 ADIAR` · `0 Validade` → `R$ 153.824` salvos):** gerado por `src/export_bi.py` aplicando `compute_trigger_decision()` na foto atual de estoque dos 60 itens.

---

### 🎯 Tela 1 — `Simulador de Recompra` (`app/pages/1_Simulador_Trigger_Level.py`)
**Esta é a tela que mais impressiona na apresentação! O que acontece cada vez que você mexe num slider:**
1. O app carrega `artifacts/models/production_pilot.joblib` (**`Lasso (L1)`** com `Pipeline`: `SimpleImputer` → `signed_log1p` → `RobustScaler` → `Lasso` dentro de `TransformedTargetRegressor(log1p)`).
2. Quando você mexe em **Chuva prevista**, **Chuva semana passada**, **Umidade**, **Selic**, **Fim de ano** ou **5º dia útil**, o código recalcula **na hora** as variáveis derivadas:
   * `drying_index` (índice de secagem da tinta = combina temperatura, umidade e chuva);
   * `post_rain_x_waterproof` (só ativa se o produto for **impermeabilizante**!);
   * `rain_x_paint_ext` (só ativa se for **tinta/massa/piso/verniz**!);
   * `weekly_holding_cost_rate` (Selic anual convertida em taxa composta semanal);
   * `shelf_life_pressure` (lote mínimo ÷ demanda até vencer).
3. Chama `prod["model"].predict(X)` → retorna **`ŷ` (Demanda Prevista em `un/sem`)**.
4. Chama os **3 modelos quantílicos LightGBM** (`lgb_shap_quantiles_pilot.joblib`: `P10`, `P50`, `P90`) → calcula a faixa **`IC80%`** e estima o desvio-padrão condicional do produto: `σ̂_y = (P90 − P50) / 1,2815` *(1,2815 é o z-score do percentil 90 na Normal!)*.
5. Passa `ŷ`, `σ̂_y`, `estoque`, `lote mínimo (MOQ)`, `múltiplo`, `prazo`, `atraso σ`, `Selic`, `margem de venda casada` e `dias até vencer` para **`compute_trigger_decision()`** (`src/optimization/trigger_level.py`):
   * Calcula **Demanda no Lead Time:** `μ_LT = ŷ × (prazo / 7)`
   * Calcula **Incerteza Combinada** (demanda + atraso do fornecedor): `σ_LT = √(LT × σ̂_y² + ŷ² × σ_atraso²)`
   * Calcula **Nível de Serviço Ótimo (Newsvendor):** `α* = c_u / (c_u + c_o)`
     * `c_u` = margem perdida se faltar 1 unidade + margem da venda casada perdida (rolo/selador/lixa);
     * `c_o` = custo de segurar 1 unidade no galpão (Selic + armazenagem 6%/ano + risco de vencer).
   * Calcula **Estoque de Segurança:** `SS = z_{α*} × σ_LT`
   * Calcula **Trigger Level (Gatilho):** `TL = μ_LT + SS`
   * **A sacada da Leroy Merlin:** se `estoque ≤ TL`, calcula o **custo esperado de adiar 1 semana** (*função de perda Normal × `c_u`*) vs. **custo esperado de comprar o lote mínimo `MOQ` hoje** (*carregamento financeiro + risco de vencimento*).
     * *Exemplo real (Suvinil Branco 18L no seu print):* `ŷ = 46,1 un/sem` (estava com *fim de ano* e *5º dia útil* marcados!), `estoque = 40`, `TL = 91,9` → como 40 está abaixo da zona crítica (`96,4%` de chance de faltar se adiar!), mandou **`COMPRAR 76 un`**, enquanto a regra fixa teria comprado **`158 un`** (o dobro!)!
6. **Gráfico SHAP embaixo:** roda `shap.TreeExplainer` **em tempo real** naquela linha específica e mostra em português quais fatores **empurraram a previsão para cima (laranja)** e quais **puxaram para baixo (azul)**.

---

### 🎨 Tela 2 — `Painel da Loja de Tintas` (`app/pages/2_Piloto_Loja_de_Tintas.py`)
Tem **4 abas**:
1. **Lista de Compras Semanal:** lê `docs/powerbi_export/lista_compras_semanal_tintas.csv` com filtros por ação, categoria e fornecedor + **botão de download em CSV e Excel `.xlsx` pronto** para o lojista enviar no WhatsApp do distribuidor.
2. **Importar CSV Real da Loja (ERP):** tem o **template oficial** (`TEMPLATE_EXPORTACAO_ERP_LOJA.csv` — sem CPF/nome de cliente!). Quando o lojista sobe o CSV/XLSX do Bling/Tiny/Omie, o código agrupa por semana, estima média/desvio móvel e roda **`compute_trigger_decision()`** em cada item real dele.
3. **Busca Fuzzy (`src/specialized/search_elastic.py`):** se o Docker `extras` estiver ligado (`ELASTIC_ENABLED=true`), consulta **Elasticsearch 8** (`fuzziness: AUTO`); sem Docker, usa **`RapidFuzz`** (similaridade de strings *WRatio*) — por isso digitar **`brnco neve fosco 18`** acha `Suvinil Fosco Completo Branco Neve 18L`!
4. **Cold-Start Tinta Nova (`src/specialized/vector_npi.py`):** inspirado no *Product Attribute AI* da RELEX. Converte a descrição de cada produto em um **vetor numérico TF-IDF (n-gramas 1–2, dim=517)** (indexável no **Qdrant** via Docker) e usa **similaridade do cosseno** para achar as `k` tintas mais parecidas — prevendo a demanda inicial da tinta nova pela média ponderada dos vizinhos!

---

### 🔬 Tela 3 — `Regressão & Estatística` (`app/pages/3_Regressao_e_Estatistica.py`)
Alterna entre **Base Real Olist** e **Catálogo Piloto de Tintas**. Tudo vem dos CSVs/PNGs gerados por `src/ml/train_regression.py` e `src/ml/statistical_tests.py`:
* **Placar dos 10 Modelos:** métricas em 10 folds temporais + `Hold-Out` + `5-Fold GroupKFold` (séries inéditas).
* **Ablação:** compara o **mesmo modelo** em `Set A` (22 features Leroy) vs. `Set B` (66 features Rende+), com `p`-valor de **Wilcoxon pareado** nas semanas de validação e **Cohen's d** (tamanho de efeito).
* **Friedman / Nemenyi / Wilcoxon:** Diagrama de Diferença Crítica + tabela Holm-Bonferroni + matriz Nemenyi.
* **Resíduos & Normalidade:** `Shapiro-Wilk`, `D'Agostino`, `ADF`, `Breusch-Pagan`, `Durbin-Watson`, `Spearman` e `VIF`.
* **SHAP:** peso percentual das features públicas vs. secretas.

---

### 🧩 Tela 4 — `K-Means, Apriori & Grafo` (`app/pages/4_KMeans_Apriori_e_Grafo.py`)
Gerada por `src/ml/unsupervised.py` e `src/specialized/graph_kits.py`:
* **`K-Means` + `PCA`:** agrega cada produto/série em 6 métricas (`média`, `receita`, `preço`, `ADI`, `CV²`, `lead time`), aplica `log1p + StandardScaler`, testa `k = 2..7` pelo **Silhouette Score** (`-1` a `+1`), escolhe **`k = 4` (perfis ABC/XYZ)**, projeta em 2D via **PCA** e prova via **Kruskal-Wallis + Dunn (Holm)** que os 4 grupos têm demandas realmente diferentes.
* **`Apriori` (`mlxtend`):** lê as cestas de compra (`2.500` cestas no piloto + pedidos multi-categoria reais no Olist) e calcula **Suporte** (% das cestas com ambos), **Confiança** (dado que levou A, % que leva B) e **Lift** (*quantas vezes mais provável* levar B junto com A do que ao acaso!).
* **Grafo de Kits (`NetworkX` + script `Cypher` Neo4j):** transforma as regras do `Apriori` em nós (produtos) e arestas (peso = `lift`). Nós com mais conexões (*hubs*) têm **maior risco de ruptura cruzada**!

---

### 📡 Tela 5 — `River Online & Drift` (`app/pages/5_Online_River_e_Drift.py`)
* **`River` (`src/ml/online_river.py`):** diferente do treino tradicional em lote (*batch*), o **`ARFRegressor`** (Adaptive Random Forest) aprende **um registro por vez** (*test-then-train*: primeiro prevê, mede o erro, depois atualiza as árvores!). Injetamos um **choque real de +48% na demanda** em 68% do stream: o detector **`ADWIN`** (*Adaptive Windowing*) percebeu a mudança na distribuição do erro (**3 drifts**) e reduziu o MAE pós-choque em **`+20,4%`** frente ao modelo congelado.
* **Séries Temporais (`src/ml/train_timeseries.py`):** compara **Holt-Winters ETS**, **Theta Model** (com suporte a `Darts`) e a soma *Bottom-Up* da nossa regressão.
* **Data/Target Drift (`src/observability/drift_monitor.py`):** compara treino vs. hold-out usando **PSI** (*Population Stability Index*: `< 0,10` estável · `0,10–0,25` atenção · `≥ 0,25` severo) e **KS-Test** (*Kolmogorov-Smirnov*).
* **Estoque Fantasma (`Isolation Forest`):** isola pontos raros (`2,5%` de contaminação) — separa **pico de obra** (venda muito acima da média) de **possível falta/estoque fantasma** (venda zero anômala).

---

### 🛡️ Tela 6 — `Federado & WebML` (`app/pages/6_Federado_e_WebML.py`)
* **ML Federado (`src/ml/federated_flower.py`):** simula **3 lojas de tintas** (*Natal Centro*, *Macaíba*, *Parnamirim*) com perfis diferentes (*non-IID*). Em **18 rodadas de `FedAvg`** (protocolo do framework **Flower**), cada loja treina localmente seus pesos `(w, b)` por gradiente descendente e **envia ao servidor APENAS 152 bytes de pesos** (18 coeficientes + 1 intercepto × 8 bytes = `152 bytes`, **0 notas fiscais!**). O servidor faz a média ponderada pelo tamanho de cada loja e devolve o modelo global. Resultado: RMSE cai de **`25,21` → `24,70`**, a apenas **`0,05`** do oráculo centralizado (`24,65`)!
* **WebML Offline (`src/ml/export_webml.py`):** treina um `Ridge` compacto em `signed_log1p` (`R² = 0,614`), exporta média, escala, coeficientes e intercepto em **`1.046 bytes` JSON**, e injeta num **HTML/JavaScript puro** dentro da página. Quando você digita qualquer número lá, **o cálculo roda dentro do Chrome/Edge sem mandar nada ao servidor Python** (`< 0,1 ms`!).

---

### 🧪 Tela 7 — `Stress-Tests Monte Carlo` (`app/pages/7_Stress_Tests_Monte_Carlo.py`)
* **Por trás:** sorteia **`2.500` cenários aleatórios extremos** (e você pode clicar no botão para rodar até **`10.000`** ao vivo!): choques log-normais de demanda, atraso de fornecedor de `0,7×` até `1,85×`, Selic de `7,5%` até `16,5%`, e validades apertadas (`35` dias+). Checa automaticamente que **nenhuma** decisão viola `qtd ≥ 0`, `qtd ≥ MOQ` ou `(qtd − MOQ) % multiplo == 0` (**0 violações!**).

---

### 📋 Tela 8 — `Canvas & Arquitetura` (`app/pages/8_Canvas_e_Arquitetura.py`)
* Mostra os **9 blocos do Canvas de Ciência de Dados**, o diagrama ER gerado por `src/ingestion/schemaspy_export.py` (lendo as chaves `PK`/`FK` reais do `SQLite`), o manifesto **Medalhão** (`data/medallion_manifest.json` com hashes `SHA-256` de cada arquivo `Bronze → Silver → Gold`) e a linhagem de governança (`docs/governance/openmetadata_catalog.json`).

---

## PARTE 2 — Dicionário Rápido de Todos os Conceitos dos Slides (Para Não Travar em Nenhuma Pergunta!)

| Termo no Slide | Significado em 1 frase simples |
| :--- | :--- |
| **`log1p(y)`** | `log(1 + y)`: comprime vendas gigantes sem dar erro quando `y = 0` (`log(1) = 0`). |
| **`signed_log1p(x)`** | `sinal(x) · log(1 + |x|)`: alinha a escala das entradas à escala do alvo `log1p(y)` — impediu os modelos lineares de explodirem! |
| **`WMAPE`** | Erro percentual ponderado pelo volume (`Σ|y − ŷ| / Σ|y|`). Muito melhor que `MAPE` no varejo porque **não divide por zero** quando um item vende 0! |
| **`Lasso (L1)`** | Regressão linear que penaliza `|coeficiente|`, **zerando automaticamente** variáveis inúteis/redundantes (zerou **45/66** no real e **36/66** no piloto!). |
| **`VIF` (*Variance Inflation Factor*)** | Mede multicolinearidade (`VIF > 10` = uma variável já é explicada pelas outras). Justifica usar `Lasso`/`Ridge`/árvores em vez de `OLS` puro. |
| **`Shapiro-Wilk`** | Testa se os dados seguem distribuição Normal (`p < 0,05` = não é normal; `W` perto de `1` = mais próximo da normal). |
| **`ADF` (*Dickey-Fuller*)** | Testa se a série temporal é estacionária (`p < 0,05` = estacionária, média/variância não explodem no tempo). |
| **`Kruskal-Wallis` + `Dunn`** | Versão não-paramétrica da ANOVA (não exige normalidade!). Testa se os clusters do `K-Means` têm distribuições diferentes de demanda; `Dunn` diz *quais pares* diferem. |
| **`Expanding Window CV`** | Validação cruzada temporal: Fold 1 treina nas semanas antigas e testa no bloco seguinte; Fold 2 amplia o treino e testa mais à frente — **nunca vê o futuro!** |
| **`GroupKFold`** | Validação cruzada onde uma série inteira fica fora do treino — prova que o modelo funciona até em **produtos/estados que nunca viu**. |
| **`Teste de Friedman`** | Compara `k` modelos (10) nos mesmos `n` folds (10) usando **postos (rankings)**, sem assumir normalidade. `p < 0,05` = existe diferença real entre os modelos. |
| **`Nemenyi` / `CD = 4,28`** | Pós-teste do Friedman: dois modelos só são estatisticamente diferentes se a distância entre seus postos médios superar a **Diferença Crítica (`CD`)**. |
| **`Wilcoxon` + `Holm`** | Teste pareado (2 a 2) comparando o campeão contra cada rival (ou `Set A` vs `Set B` na ablação). `Holm` corrige o `p`-valor para evitar "falso positivo" por testar vários pares. |
| **`Cohen's d`** | Tamanho do efeito (`0,2` pequeno, `0,5` médio, `0,8` grande). No piloto deu **`+0,639`** (efeito médio-alto!). |
| **`Breusch-Pagan`** | Testa se o erro tem variância constante (homocedasticidade). `p < 0,05` = heterocedástico (produtos que vendem mais oscilam mais em unidades → por isso usamos quantis `P10/P90`!). |
| **`Durbin-Watson`** | Mede autocorrelação nos resíduos (`≈ 2,0` é o ideal — o nosso deu **`1,85`**!). |
| **`SHAP`** | Teoria dos jogos (*Shapley values*): mede exatamente quanto cada variável somou ou subtraiu naquela previsão específica. |
| **`Pinball Loss`** | Função de erro assimétrica usada para treinar regressão quantílica (`P10`, `P50`, `P90`). |
| **`Bootstrap IC 95%`** | Reamostra os SKUs `1.000` vezes com reposição para dar uma faixa confiável de economia em `R$` (em vez de um número solto). |
| **`ADI` & `CV²`** | Matriz de *Syntetos-Boylan*: `ADI` = intervalo médio entre semanas com venda; `CV²` = variabilidade do tamanho da venda. Classifica giro suave vs. intermitente/*lumpy*. |
| **Demanda Censurada** | Quando acaba o estoque na prateleira, o sistema registra `venda = 0`, mas havia gente querendo comprar — uma limitação clássica do varejo real! |
