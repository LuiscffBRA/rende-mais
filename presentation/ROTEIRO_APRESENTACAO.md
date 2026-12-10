# Roteiro Seguro de Apresentação — **Rende+** (19 Slides · Machine Learning)

**Apresentador:** Luis Carlos *(individual)*  
**Disciplina:** Machine Learning (Regressão Contínua)  
**Slides:** [Apresentacao_RendeMais.pdf](Apresentacao_RendeMais.pdf) · [Apresentacao_RendeMais.pptx](Apresentacao_RendeMais.pptx) (**19 slides essenciais — sem armadilhas!**)  
**Duração sugerida:** **~7–8 min de slides + ~3 min de demo ao vivo no Streamlit**  
**Comando p/ abrir o Streamlit (roda 100% offline/local!):**
```powershell
cd "c:\Users\Luis\Desktop\Ciencia de dados\rende-mais"
.\.venv\Scripts\streamlit.exe run app\Home.py --server.port 8501
```

---

## Cola Rápida — O Que Falar em Cada Slide

| Slide | Tempo | Título | Fala simples (sem ler!) |
| :---: | :---: | :--- | :--- |
| **01** | 15s | **Capa · Rende+** | "Rende+: a tinta rende na parede, o seu caixa rende na loja. Projeto final individual de Machine Learning com foco em regressão." |
| **02** | 30s | **Visão Geral + App** | "Antes de entrar nos detalhes, aqui está o resumo: o Rende+ prevê as vendas da semana para ajudar o lojista a decidir se compra ou adia. Vamos passar pelo problema, dados, 10 modelos, resultados e fechar abrindo o app em Streamlit ao vivo." |
| **03** | 30s | **O Problema** | "Comprar no olhômetro perde dos dois lados: excesso trava dinheiro e vence; falta perde a venda e o kit; lote mínimo e chuva pioram tudo." |
| **04** | 30s | **Caso Leroy Merlin** | "Inspirado na notícia da disciplina: a Leroy usou Python + ML (~R$ 300/mês) para economizar R$ 121 milhões em 3 meses com lotes mínimos. Nosso foco é levar isso para as +140 mil lojas menores." |
| **05** | 30s | **A Solução (4 etapas)** | "4 passos: prevê a demanda da semana, define o gatilho de compra, decide se compra ou adia respeitando o lote mínimo e mostra tudo pronto no Streamlit." |
| **06** | 25s | **Canvas (3×3)** | "Visão geral do projeto: problema, fontes, regressão como principal + K-Means e Apriori de apoio, métricas e ganhos práticos." |
| **07** | 30s | **Por que Regressão?** | "Principal é **supervisionado de regressão** — prevê **quantas unidades** vão vender (não classificação, porque precisamos montar o pedido em R$). `K-Means` e `Apriori` são **não supervisionados** de apoio." |
| **08** | 30s | **Fontes de Dados** | "Só a Olist é do Kaggle. Clima vem da API Open-Meteo e INCC/IPCA/Selic da API do Banco Central. As 60 tintas são simuladas com clima e juros reais. Cancelados foram removidos e não há CPF." |
| **09** | 30s | **Banco de Dados** | "7 tabelas: laranja = vendas (**Fato**), azul = apoio (**Dimensão**), ligadas por `PK` (chave primária) e `FK` (chave estrangeira), e linhas tracejadas cruzam por data e estado." |
| **10** | 35s | **Leroy vs. Extras** | "À esquerda, 22 sinais públicos citados pela Leroy. À direita, +44 que criamos: pós-chuva × impermeabilizante, umidade/calor, 5º dia útil, atraso real do fornecedor, Selic/INCC, giro irregular, venda casada e validade." |
| **11** | 30s | **Escala Logarítmica** | "À esquerda, quase tudo vende 1–2 un. e poucos itens passam de 40 (`Shapiro-Wilk` mostrou que não é normal). Aplicando `log`, fica mais equilibrado (`6,37 → 1,02`) e toda média usa só semanas passadas." |
| **12** | 30s | **K-Means (Apoio 1)** | "**Não supervisionado:** agrupa os 60 produtos em 4 perfis (A campeões, B giro médio, C alto valor, D raros). Escolhemos `k = 4` olhando a nota `Silhouette`." *(Se apontar `PCA 2D` no título do gráfico: "só achatou as colunas em 2 eixos para caber no desenho". `Kruskal-Wallis`: "confirmou que os 4 grupos vendem diferente".)* |
| **13** | 30s | **Apriori (Apoio 2)** | "**Não supervisionado:** o Apriori **não** usa grafo — ele conta nas 2.500 compras o que sai junto. O grafo só **desenha** as ligações! `Lift 15,6×` = chance 15,6× maior de saírem juntos do que por acaso." |
| **14** | 40s | **10 Modelos (Lasso!)** | "Testamos os 10 algoritmos em 10 blocos no tempo (sempre treina no passado, testa no futuro). O **Lasso (L1)** venceu (`RMSE 4,01`, `R² 0,837`) porque é uma regressão linear que zera sozinha variáveis repetidas (manteve `21/66` real e `30/66` tintas)." |
| **15** | 30s | **2 Testes Estatísticos** | "**Friedman** (`p < 0,05`) provou que os modelos diferem de verdade (Lasso em 1º no ranking). **Wilcoxon** comparou 22 variáveis (cinza) vs. 66 (laranja): erro caiu **4,3% na Olist** e **4,5% nas tintas**." |
| **16** | 30s | **Financeiro: Olist** | "Na base real (10 semanas): gastou **16,5% menos** em compras (R$ 294 mil a menos empatados), derrubou estoque parado em **33%** e reduziu a perda econômica total em **15,3%** (R$ 4.070 direto no bolso), mantendo **98%** atendidas." |
| **17** | 35s | **Financeiro: Tintas** | "No piloto de tintas (3 meses): liberou **R$ 393 mil (-16,6%)** — numa loja que compra R$ 100 mil/mês, dá ~R$ 16.600/mês livres. Ponto honesto: segurou tanto que faltou 1,4% a mais; a versão base Leroy (22 vars) teve menor perda total (-26,9%). No app é só subir a margem de segurança." |
| **18** | 25s | **Gráfico + Demo** | "Resumo visual lado a lado + 2.500 cenários simulados com **0 erros de lote mínimo**. Agora vou abrir o Streamlit ao vivo!" |
| **19** | 20s | **Ganhos & Limitações** | "Ganhos práticos, limitações honestas (e-commerce vs. loja física, falta mascara venda) e próximos passos (piloto real com ERP e WhatsApp). Obrigado!" |

---

## O Que Abrir no Streamlit ao Vivo (Fique nas 2 primeiras telas!)

Para ir direto ao ponto **sem abrir assunto difícil à toa**, mostre:

1. **`Home`:** mostra o visual do app, o campeão **`Lasso (L1)`**, a economia (**`16,5%`** real / **`16,6%`** tintas) e o resumo da semana (**41 COMPRAR · 19 ADIAR → R$ 153.824 economizados**).
2. **`1 — Simulador Trigger Level`:**
   - Escolha **Suvinil Fosco Branco Neve 18L**, diminua/aumente o **estoque** e suba a **chuva prevista** para `120 mm` — o gráfico e a decisão (`COMPRAR` / `ADIAR`) mudam na hora!
   - Troque para **Vedacit Vedapren 18kg** (impermeabilizante) e suba a **chuva da semana passada** para `140 mm` — a previsão sobe (efeito infiltração!).
3. *(Opcional, só se sobrar tempo)* **`2 — Piloto Loja de Tintas`:** mostra a tabela pronta para baixar em Excel `.xlsx` e a aba de enviar planilha própria (CSV).

**Se o professor perguntar sobre as outras abas do menu lateral (3 a 8):**
> *"São módulos extras de apoio que implementei para deixar o app mais completo (resíduos detalhados, acompanhamento contínuo, simulação de múltiplas lojas e documentação do banco), mas o núcleo do trabalho é a regressão semanal e o simulador."*

---

## Siglas Rápidas (Só as que aparecem nos 16 slides)

- **`ERP`:** sistema de caixa/gestão da loja (Bling, Tiny, Omie).
- **`RMSE`:** erro médio em unidades, punindo mais erros grandes *(menor = melhor)*.
- **`WMAPE`:** erro em `%` dando mais peso ao que vende mais *(menor = melhor)*.
- **`R²`:** nota de `0` a `1` do quanto o modelo explica as vendas *(mais perto de 1 = melhor; nosso = `0,837`)*.
- **`Lasso (L1)`:** regressão linear que soma uma multa `alpha × |peso|` e **zera sozinha** as variáveis repetidas (`21/66` real, `30/66` tintas).
- **`Ridge (L2)`:** parecido com o Lasso, mas só encolhe os pesos (`peso²`) sem zerar.
- **`Lift`:** quantas vezes mais provável dois itens saírem juntos do que por acaso (`1` = acaso).
- **`p < 0,05`:** significa que a diferença encontrada no teste estatístico é real (não foi sorte).
