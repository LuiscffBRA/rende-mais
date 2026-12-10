# Plano Comercial & Implantação Real — **Rende+** (Piloto Loja de Tintas)

> **Tese:** Democratizar a inteligência de reposição que economizou **R$ 121 milhões em 3 meses na Leroy Merlin** (~R$ 300/mês de infra) para as **+140 mil lojas independentes de tintas e materiais de construção do Brasil**.  
> **Slogan:** *"Rende+ — A tinta rende na parede, o seu caixa rende na loja."*

---

## 1. Posicionamento Competitivo

| Solução | Custo Mensal | Previsão com Clima/Macro | Otimizador `MOQ` (*Trigger Level*) | Explicabilidade (`SHAP`) | Público-Alvo |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **RELEX Solutions** | Enterprise (muito alto) | ✅ | ✅ (+ script interno) | Parcial | Gigantes (Leroy Merlin, Carrefour) |
| **ERP PME (Bling/Tiny/Omie)** | R$ 100 – R$ 500 | ❌ (média simples) | ❌ | ❌ | Lojas pequenas (só estoque mínimo fixo) |
| **Planilha Excel / "Feeling"** | "Grátis" (perda oculta) | ❌ | ❌ | ❌ | Maioria das lojas de tintas |
| **Rende+ (Nossa Solução)** | **R$ 247 – R$ 997** | **✅ (Open-Meteo + BCB)** | **✅ (Newsvendor + validade)** | **✅ (SHAP + PT-BR)** | **Lojas de tintas, ferragens e construção PME** |

---

## 2. O Que Pedir no Piloto (Loja Parceira — 100% LGPD)

Use o arquivo modelo pronto em `data/pilot_paint_store/TEMPLATE_EXPORTACAO_ERP_LOJA.csv`.  
**NENHUM dado pessoal de cliente (CPF, nome, telefone) é necessário!**

| Coluna | Obrigatória? | Exemplo |
| :--- | :---: | :--- |
| `data_venda` | ✅ | `2026-11-02` |
| `codigo_sku` | ✅ | `TIN-001` |
| `descricao_produto` | ✅ | `Suvinil Fosco Branco Neve 18L` |
| `categoria` | ✅ | `Tinta Acrilica 18L` |
| `fornecedor` | Recomendada | `BASF/Suvinil` |
| `quantidade_vendida` | ✅ | `4` |
| `preco_venda_unit` | ✅ | `449.90` |
| `custo_compra_unit` | ✅ | `295.00` |
| `estoque_atual` | ✅ | `12` |
| `lote_minimo_compra` | Recomendada | `6` |
| `lead_time_medio_dias` | Recomendada | `7` |
| `dias_ate_vencimento` | Opcional | `540` |

---

## 3. Roteiro de 90 Dias (Do Piloto ao Faturamento)

1. **Dias 1–15 (Diagnóstico Gratuito):** Exportar 12–24 meses de vendas do ERP → rodar no **Rende+** → entregar relatório gratuito de *"Onde está o dinheiro parado no seu galpão + top 10 riscos de ruptura + itens perto de vencer"*.
2. **Dias 16–60 (Piloto Assistido):** Toda segunda-feira de manhã, gerar a **Lista de Compras Recomendada (Excel/WhatsApp)** comparando o pedido que o lojista faria vs. a sugestão do `Trigger Level`.
3. **Dias 61–90 (Prova de ROI Real):** Medir redução de compras paradas (`R$`), nível de disponibilidade (`OSA %`) e zero perdas por validade → transformar no **Estudo de Caso nº 1** (com depoimento real do dono).
4. **Mês 4+ (Escala SaaS):** Prospectar lojas de tintas da Grande Natal / RN e depois Brasil inteiro via integração nativa com Bling, Tiny, Omie e XML de NF-e.

---

## 4. Planos de Preço & Projeção de Receita (SaaS B2B)

| Plano | Preço/mês | Inclui |
| :--- | :---: | :--- |
| **Starter** *(1 loja)* | **R$ 247/mês** | Upload CSV/XML NF-e, previsão semanal c/ clima, lista de compras *Trigger Level* + `MOQ`, alertas de validade. |
| **Pro** *(1–3 lojas)* | **R$ 497/mês** | Tudo do Starter + integração automática ERP (Bling/Tiny/Omie), resumo semanal no WhatsApp, `Apriori` (kits) e *estoque fantasma*. |
| **Rede** *(4+ lojas / franquias)* | **R$ 997/mês** | Multi-loja, **ML Federado (`Flower`)** com benchmark sem expor notas fiscais, API REST e dashboard BI dedicado. |

* **Custo de infra por loja:** ~R$ 15 – R$ 35/mês em nuvem → **margem bruta > 85%**.
* **Payback para o lojista:** se evitar comprar **1 única caixa fechada errada** de tinta premium 18L (~R$ 1.800), o **Rende+ já se paga por 6 meses!**
* **Simulação de escala:** 30 lojas no ticket médio de R$ 400 = **R$ 12.000/mês (MRR)** · 150 lojas = **R$ 60.000/mês (R$ 720k/ano ARR)**.
