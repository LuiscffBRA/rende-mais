"""Gerador de base PILOTO SIMULADA de Loja de Tintas (calibrada com clima REAL de Natal/RN + BCB real).

AVISO DE TRANSPARENCIA CIENTIFICA:
Este dataset e EXPLICITAMENTE rotulado como SIMULADO/PILOTO para exemplificar
a implantacao comercial na loja de tintas do pai da cunhada e rodar milhares
de testes de estresse (Monte Carlo) antes da exportacao do ERP real da loja.
Os dados climáticos (Open-Meteo Natal/RN 2024-2026) e macroeconômicos (BCB SGS
INCC-DI, Selic, IPCA 2024-2026) sao 100% REAIS.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import holidays
import numpy as np
import pandas as pd

from src.config import BRONZE_DIR, METRICS_DIR, PILOT_DIR, RANDOM_SEED


@dataclass(frozen=True)
class PaintSpec:
    sku: str
    descricao: str
    marca: str
    linha: str
    categoria: str
    fornecedor: str
    volume_l: float
    peso_kg: float
    custo_brl: float
    preco_brl: float
    moq: int
    multiplo_caixa: int
    lead_time_mean: float
    lead_time_std: float
    validade_meses: int
    base_weekly_demand: float
    rain_effect: float          # negativo = pintura externa cai c/ chuva
    post_rain_effect: float     # positivo = impermeabilizante sobe pos-chuva!
    humidity_effect: float      # negativo = umidade alta atrasa secagem
    intermittent_prob: float    # prob de semana sem venda (demanda lumpy)
    kit_group: str


def _build_catalog() -> list[PaintSpec]:
    return [
        # --- Tintas Acrilicas 18L (alto giro / campeoes de venda) ---
        PaintSpec("TIN-001", "Suvinil Fosco Completo Branco Neve 18L", "Suvinil", "Premium", "Tinta Acrilica 18L", "BASF/Suvinil", 18.0, 24.5, 295.0, 449.9, 6, 2, 7.0, 1.8, 36, 28.0, -0.22, 0.05, -0.15, 0.0, "pintura_parede"),
        PaintSpec("TIN-002", "Suvinil Fosco Completo Gelo 18L", "Suvinil", "Premium", "Tinta Acrilica 18L", "BASF/Suvinil", 18.0, 24.5, 298.0, 459.9, 6, 2, 7.0, 1.8, 36, 16.0, -0.20, 0.04, -0.14, 0.02, "pintura_parede"),
        PaintSpec("TIN-003", "Suvinil Toque de Seda Branco 18L", "Suvinil", "Premium", "Tinta Acrilica 18L", "BASF/Suvinil", 18.0, 24.0, 335.0, 519.9, 4, 2, 8.0, 2.2, 36, 11.0, -0.18, 0.03, -0.12, 0.05, "pintura_parede"),
        PaintSpec("TIN-004", "Coral Rende Muito Branco Fosco 18L", "Coral", "Standard", "Tinta Acrilica 18L", "AkzoNobel/Coral", 18.0, 25.0, 215.0, 339.9, 8, 4, 6.0, 1.5, 36, 36.0, -0.25, 0.06, -0.16, 0.0, "pintura_parede"),
        PaintSpec("TIN-005", "Coral Rende Muito Palha 18L", "Coral", "Standard", "Tinta Acrilica 18L", "AkzoNobel/Coral", 18.0, 25.0, 220.0, 349.9, 8, 4, 6.0, 1.5, 36, 14.0, -0.22, 0.04, -0.14, 0.04, "pintura_parede"),
        PaintSpec("TIN-006", "Coral Rende Muito Cinza Cromo 18L", "Coral", "Standard", "Tinta Acrilica 18L", "AkzoNobel/Coral", 18.0, 25.0, 224.0, 359.9, 6, 2, 6.5, 1.9, 36, 12.0, -0.20, 0.04, -0.12, 0.05, "pintura_parede"),
        PaintSpec("TIN-007", "Sherwin-Williams Metalatex Branco 18L", "Sherwin-Williams", "Premium", "Tinta Acrilica 18L", "Sherwin-Williams", 18.0, 24.2, 310.0, 479.9, 6, 2, 9.0, 2.8, 36, 9.5, -0.28, 0.05, -0.18, 0.08, "pintura_fachada"),
        PaintSpec("TIN-008", "Suvinil Protecao Total Fachada Branco 18L", "Suvinil", "Emborrachada", "Tinta Acrilica 18L", "BASF/Suvinil", 18.0, 25.5, 390.0, 589.9, 4, 2, 10.0, 3.0, 24, 6.5, -0.35, 0.25, -0.20, 0.15, "pintura_fachada"),
        PaintSpec("TIN-009", "Coral Sol & Chuva Branco 18L", "Coral", "Emborrachada", "Tinta Acrilica 18L", "AkzoNobel/Coral", 18.0, 25.2, 365.0, 549.9, 4, 2, 8.0, 2.4, 24, 7.2, -0.32, 0.28, -0.18, 0.12, "pintura_fachada"),
        PaintSpec("TIN-010", "Tinta Economica Obra Branco 18L", "Lukscolor", "Economica", "Tinta Acrilica 18L", "Distribuidora NE", 18.0, 23.0, 132.0, 209.9, 12, 6, 5.0, 1.2, 24, 24.0, -0.15, 0.02, -0.10, 0.0, "pintura_parede"),
        # --- Tintas Acrilicas 3,6L (galao reforma rapida) ---
        PaintSpec("TIN-011", "Suvinil Fosco Completo Branco Neve 3,6L", "Suvinil", "Premium", "Tinta Acrilica 3,6L", "BASF/Suvinil", 3.6, 5.1, 78.0, 124.9, 12, 4, 7.0, 1.8, 36, 32.0, -0.16, 0.04, -0.10, 0.0, "pintura_parede"),
        PaintSpec("TIN-012", "Suvinil Fosco Completo Areia 3,6L", "Suvinil", "Premium", "Tinta Acrilica 3,6L", "BASF/Suvinil", 3.6, 5.1, 80.0, 129.9, 8, 4, 7.0, 1.8, 36, 10.0, -0.14, 0.03, -0.10, 0.08, "pintura_parede"),
        PaintSpec("TIN-013", "Coral Decora Matte Branco 3,6L", "Coral", "Super Premium", "Tinta Acrilica 3,6L", "AkzoNobel/Coral", 3.6, 5.2, 89.0, 144.9, 8, 4, 6.5, 1.7, 36, 15.0, -0.14, 0.03, -0.09, 0.04, "pintura_parede"),
        PaintSpec("TIN-014", "Coral Decora Seda Preto Fosco 3,6L", "Coral", "Super Premium", "Tinta Acrilica 3,6L", "AkzoNobel/Coral", 3.6, 5.0, 96.0, 159.9, 6, 2, 9.0, 2.6, 24, 3.2, -0.10, 0.0, -0.08, 0.35, "decoracao"),
        PaintSpec("TIN-015", "Suvinil Cimento Queimado Pedra 5kg", "Suvinil", "Efeitos", "Tinta Acrilica 3,6L", "BASF/Suvinil", 3.6, 5.0, 105.0, 179.9, 6, 2, 11.0, 3.2, 18, 2.8, -0.08, 0.0, -0.12, 0.42, "decoracao"),
        PaintSpec("TIN-016", "Coral Rende Muito Azul Profundo 3,6L", "Coral", "Standard", "Tinta Acrilica 3,6L", "AkzoNobel/Coral", 3.6, 5.1, 64.0, 104.9, 8, 4, 6.5, 1.8, 36, 4.5, -0.12, 0.0, -0.10, 0.28, "decoracao"),
        # --- Bases Tintometricas (maquina de cores!) ---
        PaintSpec("BAS-001", "Base A Tintometrica Fosco 18L", "Suvinil", "Sistema SelfColor", "Base Tintometrica", "BASF/Suvinil", 18.0, 24.0, 285.0, 459.0, 6, 2, 8.0, 2.5, 24, 15.0, -0.18, 0.04, -0.12, 0.03, "tintometrico"),
        PaintSpec("BAS-002", "Base B Tintometrica Fosco 18L", "Suvinil", "Sistema SelfColor", "Base Tintometrica", "BASF/Suvinil", 18.0, 23.5, 279.0, 449.0, 4, 2, 9.0, 2.9, 24, 6.8, -0.18, 0.03, -0.12, 0.14, "tintometrico"),
        PaintSpec("BAS-003", "Base C Tintometrica Fosco 18L", "Suvinil", "Sistema SelfColor", "Base Tintometrica", "BASF/Suvinil", 18.0, 22.8, 272.0, 439.0, 4, 2, 10.0, 3.4, 18, 2.6, -0.15, 0.02, -0.10, 0.45, "tintometrico"),
        PaintSpec("BAS-004", "Base A Tintometrica Fosco 3,6L", "Suvinil", "Sistema SelfColor", "Base Tintometrica", "BASF/Suvinil", 3.6, 4.9, 72.0, 119.9, 12, 4, 8.0, 2.5, 24, 21.0, -0.15, 0.03, -0.10, 0.02, "tintometrico"),
        PaintSpec("BAS-005", "Base C Tintometrica Toque Seda 3,6L", "Suvinil", "Sistema SelfColor", "Base Tintometrica", "BASF/Suvinil", 3.6, 4.6, 79.0, 134.9, 8, 4, 11.0, 3.5, 18, 2.1, -0.12, 0.0, -0.09, 0.50, "tintometrico"),
        PaintSpec("BAS-006", "Corante Universal Ocre 1L (Maquina)", "Suvinil", "Sistema SelfColor", "Base Tintometrica", "BASF/Suvinil", 1.0, 1.4, 58.0, 99.0, 6, 3, 12.0, 3.8, 12, 4.0, -0.10, 0.0, -0.05, 0.25, "tintometrico"),
        # --- Impermeabilizantes (DISPARAM apos chuva!) ---
        PaintSpec("IMP-001", "Vedacit Vedapren Parede Branco 18kg", "Vedacit", "Impermeabilizacao", "Impermeabilizante", "Vedacit", 18.0, 18.0, 245.0, 389.9, 4, 2, 9.0, 2.6, 18, 9.0, -0.08, 0.62, 0.12, 0.08, "impermeabilizacao"),
        PaintSpec("IMP-002", "Vedacit Vedapren Fast Manta Liquida 18kg", "Vedacit", "Impermeabilizacao", "Impermeabilizante", "Vedacit", 18.0, 18.0, 290.0, 449.9, 4, 2, 9.5, 2.8, 18, 7.5, -0.05, 0.72, 0.15, 0.10, "impermeabilizacao"),
        PaintSpec("IMP-003", "Quartzolit Tecplus Top Semiflexivel 18kg", "Quartzolit", "Impermeabilizacao", "Impermeabilizante", "Saint-Gobain", 18.0, 18.0, 88.0, 144.9, 10, 5, 7.5, 2.0, 12, 13.0, -0.04, 0.58, 0.10, 0.05, "impermeabilizacao"),
        PaintSpec("IMP-004", "Vedacit Aditivo Impermeabilizante 3,6L", "Vedacit", "Impermeabilizacao", "Impermeabilizante", "Vedacit", 3.6, 3.8, 42.0, 69.9, 12, 4, 8.0, 2.2, 24, 15.0, 0.02, 0.48, 0.08, 0.04, "impermeabilizacao"),
        PaintSpec("IMP-005", "Suvinil Zero Mofo Tratamento 3,6L", "Suvinil", "Protecao", "Impermeabilizante", "BASF/Suvinil", 3.6, 4.2, 68.0, 114.9, 8, 4, 8.0, 2.0, 18, 8.0, 0.05, 0.55, 0.25, 0.12, "impermeabilizacao"),
        PaintSpec("IMP-006", "Manta Asfaltica Aluminizada 10m x 1m", "Vedacit", "Cobertura", "Impermeabilizante", "Vedacit", 10.0, 29.0, 178.0, 289.9, 5, 1, 11.0, 3.5, 24, 5.2, -0.06, 0.68, 0.14, 0.20, "impermeabilizacao"),
        # --- Massas, Seladores & Preparacao (kit de parede!) ---
        PaintSpec("MAS-001", "Coral Massa Corrida PVA 25kg", "Coral", "Preparacao", "Massa e Selador", "AkzoNobel/Coral", 15.0, 25.0, 54.0, 89.9, 12, 4, 5.5, 1.4, 18, 38.0, -0.20, 0.04, -0.18, 0.0, "pintura_parede"),
        PaintSpec("MAS-002", "Suvinil Massa Acrilica Exterior 25kg", "Suvinil", "Preparacao", "Massa e Selador", "BASF/Suvinil", 15.0, 25.0, 108.0, 169.9, 8, 4, 7.0, 1.9, 18, 19.0, -0.28, 0.18, -0.20, 0.02, "pintura_fachada"),
        PaintSpec("MAS-003", "Suvinil Selador Acrilico 18L", "Suvinil", "Preparacao", "Massa e Selador", "BASF/Suvinil", 18.0, 22.0, 138.0, 219.9, 8, 2, 7.0, 1.8, 24, 22.0, -0.22, 0.06, -0.15, 0.0, "pintura_parede"),
        PaintSpec("MAS-004", "Coral Fundo Preparador de Paredes 18L", "Coral", "Preparacao", "Massa e Selador", "AkzoNobel/Coral", 18.0, 19.5, 182.0, 289.9, 6, 2, 6.5, 1.8, 24, 11.5, -0.20, 0.14, -0.12, 0.05, "pintura_fachada"),
        PaintSpec("MAS-005", "Massa Corrida Galao 5,8kg", "Coral", "Preparacao", "Massa e Selador", "AkzoNobel/Coral", 3.6, 5.8, 21.0, 36.9, 16, 4, 5.5, 1.4, 18, 34.0, -0.14, 0.04, -0.12, 0.0, "pintura_parede"),
        PaintSpec("MAS-006", "Resina Acrilica Base Agua Pedras 18L", "Hydronorth", "Protecao", "Massa e Selador", "Distribuidora NE", 18.0, 18.8, 228.0, 359.9, 4, 2, 10.0, 3.0, 18, 4.2, -0.30, 0.12, -0.22, 0.25, "pintura_fachada"),
        # --- Esmaltes, Vernizes & Epoxi ---
        PaintSpec("ESM-001", "Coralit Esmalte Sintetico Branco 3,6L", "Coral", "Madeira e Metal", "Esmalte e Verniz", "AkzoNobel/Coral", 3.6, 4.3, 98.0, 154.9, 8, 4, 6.5, 1.6, 36, 17.0, -0.14, 0.02, -0.12, 0.02, "madeira_metal"),
        PaintSpec("ESM-002", "Coralit Esmalte Sintetico Preto 900ml", "Coral", "Madeira e Metal", "Esmalte e Verniz", "AkzoNobel/Coral", 0.9, 1.1, 31.0, 49.9, 12, 6, 6.5, 1.6, 36, 22.0, -0.10, 0.0, -0.08, 0.02, "madeira_metal"),
        PaintSpec("ESM-003", "Suvinil Verniz Maritimo Brilhante 3,6L", "Suvinil", "Madeira e Metal", "Esmalte e Verniz", "BASF/Suvinil", 3.6, 3.5, 112.0, 179.9, 6, 2, 8.0, 2.1, 24, 9.5, -0.24, 0.08, -0.18, 0.08, "madeira_metal"),
        PaintSpec("ESM-004", "Zarcao Fundo Anticorrosivo 3,6L", "Sherwin-Williams", "Madeira e Metal", "Esmalte e Verniz", "Sherwin-Williams", 3.6, 4.8, 92.0, 149.9, 6, 2, 9.5, 2.8, 24, 7.0, -0.18, 0.12, -0.14, 0.12, "madeira_metal"),
        PaintSpec("ESM-005", "Tinta Epoxi Piso Industrial Cinza 3,6L", "Sherwin-Williams", "Industrial", "Esmalte e Verniz", "Sherwin-Williams", 3.6, 4.9, 185.0, 299.9, 4, 2, 12.0, 4.0, 12, 2.9, -0.12, 0.0, -0.16, 0.42, "industrial"),
        PaintSpec("ESM-006", "Catalisador Epoxi Bicomponent 900ml", "Sherwin-Williams", "Industrial", "Esmalte e Verniz", "Sherwin-Williams", 0.9, 1.0, 69.0, 114.9, 6, 2, 12.0, 4.0, 9, 2.8, -0.12, 0.0, -0.16, 0.42, "industrial"),
        # --- Solventes & Diluentes ---
        PaintSpec("SOL-001", "Aguarras Mineral 900ml", "Anjo", "Solventes", "Solvente", "Distribuidora NE", 0.9, 0.8, 12.5, 22.9, 24, 12, 4.5, 1.1, 36, 46.0, -0.10, 0.0, -0.05, 0.0, "madeira_metal"),
        PaintSpec("SOL-002", "Thinner 2750 Padrao 5L", "Anjo", "Solventes", "Solvente", "Distribuidora NE", 5.0, 4.3, 56.0, 92.9, 8, 4, 5.0, 1.3, 36, 18.0, -0.10, 0.0, -0.06, 0.03, "madeira_metal"),
        PaintSpec("SOL-003", "Thinner PU Automotivo 900ml", "Anjo", "Solventes", "Solvente", "Distribuidora NE", 0.9, 0.85, 19.0, 34.9, 18, 6, 6.0, 1.8, 24, 11.0, -0.06, 0.0, -0.08, 0.12, "industrial"),
        # --- Acessorios (Atlas / Tigre — altissimo giro + venda casada!) ---
        PaintSpec("ACE-001", "Rolo de La Antigota Atlas 23cm", "Atlas", "Acessorios", "Acessorio", "Pinceis Atlas", 0.5, 0.25, 14.0, 27.9, 24, 12, 6.0, 1.5, 60, 62.0, -0.18, 0.05, -0.10, 0.0, "pintura_parede"),
        PaintSpec("ACE-002", "Cabo Suporte Gaiola Rolo 23cm", "Atlas", "Acessorios", "Acessorio", "Pinceis Atlas", 0.4, 0.30, 8.5, 17.9, 24, 12, 6.0, 1.5, 60, 38.0, -0.18, 0.05, -0.10, 0.0, "pintura_parede"),
        PaintSpec("ACE-003", "Trincha Media 2 Polegadas Tigre", "Tigre", "Acessorios", "Acessorio", "Pinceis Tigre", 0.2, 0.10, 6.2, 13.9, 36, 12, 6.5, 1.6, 60, 74.0, -0.14, 0.04, -0.08, 0.0, "pintura_parede"),
        PaintSpec("ACE-004", "Lixa Massa Parede 220 (Pct 10un)", "Norton", "Abrasivos", "Acessorio", "Saint-Gobain", 0.3, 0.25, 9.8, 19.9, 30, 10, 7.0, 1.8, 60, 68.0, -0.18, 0.04, -0.12, 0.0, "pintura_parede"),
        PaintSpec("ACE-005", "Fita Crepe Imobiliaria 48mm x 50m", "3M", "Fitas", "Acessorio", "Distribuidora NE", 0.3, 0.22, 11.2, 22.9, 36, 12, 5.0, 1.2, 24, 80.0, -0.16, 0.04, -0.09, 0.0, "pintura_parede"),
        PaintSpec("ACE-006", "Lona Plastica Preta Protecao 4x5m", "Vonder", "Protecao", "Acessorio", "Distribuidora NE", 0.8, 1.2, 13.5, 26.9, 20, 10, 5.5, 1.4, 60, 31.0, -0.14, 0.15, -0.05, 0.02, "pintura_parede"),
        PaintSpec("ACE-007", "Desempenadeira Aco Lisa 12x25cm", "Atlas", "Ferramentas", "Acessorio", "Pinceis Atlas", 0.5, 0.35, 18.0, 34.9, 12, 6, 6.5, 1.7, 60, 17.0, -0.16, 0.08, -0.10, 0.05, "pintura_parede"),
        PaintSpec("ACE-008", "Bandeja de Pintura Grande 23cm", "Atlas", "Acessorios", "Acessorio", "Pinceis Atlas", 2.5, 0.40, 7.5, 15.9, 24, 12, 6.0, 1.5, 60, 42.0, -0.18, 0.04, -0.10, 0.0, "pintura_parede"),
        PaintSpec("ACE-009", "Extensor Telescopico 3m Aluminio", "Atlas", "Ferramentas", "Acessorio", "Pinceis Atlas", 1.5, 0.90, 48.0, 84.9, 6, 3, 8.0, 2.4, 60, 5.5, -0.20, 0.04, -0.10, 0.22, "pintura_fachada"),
        PaintSpec("ACE-010", "Espatula Aco Inox 8cm", "Tigre", "Ferramentas", "Acessorio", "Pinceis Tigre", 0.2, 0.15, 9.0, 18.9, 24, 12, 6.5, 1.6, 60, 29.0, -0.15, 0.06, -0.08, 0.02, "pintura_parede"),
        # --- Tinta Piso & Demarcacao ---
        PaintSpec("PIS-001", "Suvinil Tinta Piso Cinza Escuro 18L", "Suvinil", "Pisos", "Tinta Piso", "BASF/Suvinil", 18.0, 24.8, 255.0, 399.9, 4, 2, 8.0, 2.2, 36, 8.5, -0.32, 0.05, -0.18, 0.10, "pintura_fachada"),
        PaintSpec("PIS-002", "Coral Tinta Piso Concreto 18L", "Coral", "Pisos", "Tinta Piso", "AkzoNobel/Coral", 18.0, 24.5, 232.0, 369.9, 6, 2, 7.0, 1.9, 36, 10.5, -0.30, 0.04, -0.16, 0.06, "pintura_fachada"),
        PaintSpec("PIS-003", "Tinta Demarcacao Viaria Amarela 3,6L", "Lukscolor", "Sinalizacao", "Tinta Piso", "Distribuidora NE", 3.6, 5.2, 84.0, 139.9, 6, 2, 10.0, 3.0, 18, 2.4, -0.28, 0.0, -0.15, 0.45, "industrial"),
        # --- Automotiva & Spray (cauda longa / margem alta) ---
        PaintSpec("SPR-001", "Spray Uso Geral Preto Fosco 400ml", "Tekbond", "Spray", "Spray e Reparo", "Saint-Gobain", 0.4, 0.38, 10.5, 21.9, 24, 6, 5.5, 1.4, 36, 48.0, -0.08, 0.0, -0.06, 0.0, "decoracao"),
        PaintSpec("SPR-002", "Spray Uso Geral Branco Brilhante 400ml", "Tekbond", "Spray", "Spray e Reparo", "Saint-Gobain", 0.4, 0.38, 10.5, 21.9, 24, 6, 5.5, 1.4, 36, 41.0, -0.08, 0.0, -0.06, 0.0, "decoracao"),
        PaintSpec("SPR-003", "Spray Alta Temperatura 600C Preto 400ml", "Tekbond", "Spray", "Spray e Reparo", "Saint-Gobain", 0.4, 0.40, 19.5, 36.9, 12, 6, 8.0, 2.5, 24, 4.8, -0.05, 0.0, -0.04, 0.25, "industrial"),
        PaintSpec("SPR-004", "Spray Metalico Cobre Decorativo 400ml", "ColorGin", "Spray", "Spray e Reparo", "Sherwin-Williams", 0.4, 0.39, 24.0, 44.9, 12, 6, 9.5, 2.8, 24, 3.1, -0.05, 0.0, -0.04, 0.38, "decoracao"),
    ]


def generate_pilot_paint_store() -> dict[str, int]:
    """Gera catalogo, historico semanal 2024-2026 (c/ clima REAL de Natal/RN + BCB real), cestas e template CSV."""
    print("=== [Rende+] Gerando Base Piloto SIMULADA — Loja de Tintas (Natal/RN) ===")
    rng = np.random.default_rng(RANDOM_SEED)
    catalog = _build_catalog()

    # Clima REAL de Natal/RN
    w_path = BRONZE_DIR / "open_meteo_natal_rn_2024_2026.csv"
    weather = pd.read_csv(w_path)
    weather["date"] = pd.to_datetime(weather["time"])
    weather["week_start"] = weather["date"] - pd.to_timedelta(weather["date"].dt.day_of_week, unit="D")
    w_week = (
        weather.groupby("week_start", as_index=False)
        .agg(
            temp_mean_c=("temperature_2m_mean", "mean"),
            temp_max_c=("temperature_2m_max", "max"),
            temp_min_c=("temperature_2m_min", "min"),
            precip_sum_mm=("precipitation_sum", "sum"),
            humidity_mean_pct=("relative_humidity_2m_mean", "mean"),
            dry_days_week=("precipitation_sum", lambda s: int((s < 1.0).sum())),
        )
        .sort_values("week_start")
        .reset_index(drop=True)
    )
    w_week["temp_amplitude_c"] = w_week["temp_max_c"] - w_week["temp_min_c"]
    w_week["precip_lag_1w"] = w_week["precip_sum_mm"].shift(1).fillna(0.0)
    w_week["precip_lag_2w"] = w_week["precip_sum_mm"].shift(2).fillna(0.0)
    w_week["precip_roll_2w"] = w_week["precip_sum_mm"].rolling(2, min_periods=1).sum()
    w_week["precip_roll_4w"] = w_week["precip_sum_mm"].rolling(4, min_periods=1).sum()

    # Macro REAL BCB SGS
    macro = pd.read_csv(BRONZE_DIR / "bcb_macro_series.csv", parse_dates=["year_month"])
    w_week["year_month"] = w_week["week_start"].dt.to_period("M").dt.to_timestamp()
    w_week = w_week.merge(macro, on="year_month", how="left").ffill().bfill()

    br_holidays = holidays.Brazil(years=[2024, 2025, 2026])
    rain_std = max(float(w_week["precip_sum_mm"].std()), 1.0)
    rain_mean = float(w_week["precip_sum_mm"].mean())
    hum_mean = float(w_week["humidity_mean_pct"].mean())
    hum_std = max(float(w_week["humidity_mean_pct"].std()), 1.0)

    # Catalogo
    cat_rows = []
    for p in catalog:
        # Foto realista do estoque atual (mistura itens saudaveis, sobrestoque e risco de ruptura!)
        regime = rng.choice(["ok", "low", "over"], p=[0.48, 0.27, 0.25])
        if regime == "low":
            stock = max(0, int(round(p.base_weekly_demand * rng.uniform(0.25, 0.95))))
        elif regime == "over":
            stock = int(round(p.base_weekly_demand * rng.uniform(4.5, 9.5)))
        else:
            stock = int(round(p.base_weekly_demand * rng.uniform(1.4, 3.2)))
        rem_days = int(rng.uniform(0.18, 0.92) * p.validade_meses * 30)
        cat_rows.append(
            {
                "codigo_sku": p.sku,
                "descricao_produto": p.descricao,
                "marca": p.marca,
                "linha": p.linha,
                "categoria": p.categoria,
                "fornecedor": p.fornecedor,
                "volume_litros": p.volume_l,
                "peso_kg": p.peso_kg,
                "custo_compra_unit": p.custo_brl,
                "preco_venda_unit": p.preco_brl,
                "margem_unit_brl": round(p.preco_brl - p.custo_brl, 2),
                "lote_minimo_compra": p.moq,
                "multiplo_caixa": p.multiplo_caixa,
                "lead_time_medio_dias": p.lead_time_mean,
                "lead_time_std_dias": p.lead_time_std,
                "validade_meses": p.validade_meses,
                "dias_ate_vencimento": rem_days,
                "estoque_atual": stock,
                "em_transito": int(p.moq if (regime == "low" and rng.random() < 0.2) else 0),
                "kit_group": p.kit_group,
                "is_simulated": True,
            }
        )
    df_cat = pd.DataFrame(cat_rows)

    # Historico semanal (60 SKUs x ~152 semanas = ~9.120 linhas!)
    sales_rows = []
    for p in catalog:
        # Pequeno ciclo de preco / promocao
        price_factor = 1.0
        for _, wr in w_week.iterrows():
            ws = wr["week_start"]
            month = ws.month
            # Sazonalidade real de loja de tintas (pico nov/dez pre-Natal, leve alta jan/fev e set/out)
            season = 1.0 + 0.28 * (month in (11, 12)) + 0.10 * (month in (9, 10)) - 0.14 * (month in (5, 6))
            # Payday pulse (semana contendo dia 5 ou dia 20)
            days_in_w = [(ws + pd.Timedelta(days=d)).day for d in range(7)]
            payday = 1.0 if (5 in days_in_w or 6 in days_in_w) else (0.5 if 20 in days_in_w else 0.0)
            hol_cnt = sum(1 for d in range(7) if (ws + pd.Timedelta(days=d)).date() in br_holidays)
            # Promocao esporadica
            promo = 1 if rng.random() < 0.08 else 0
            disc = round(float(rng.uniform(0.08, 0.18)), 3) if promo else 0.0
            incc_drift = 1.0 + 0.004 * (wr["incc_di"] - 0.5)
            price_factor = np.clip(price_factor * incc_drift, 0.96, 1.18)
            unit_price = round(p.preco_brl * price_factor * (1.0 - disc), 2)

            z_rain = (wr["precip_sum_mm"] - rain_mean) / rain_std
            z_post_rain = (wr["precip_lag_1w"] + 0.7 * wr["precip_lag_2w"] - 1.7 * rain_mean) / (1.5 * rain_std)
            z_hum = (wr["humidity_mean_pct"] - hum_mean) / hum_std

            climate_mult = np.exp(
                np.clip(
                    p.rain_effect * z_rain
                    + p.post_rain_effect * z_post_rain
                    + p.humidity_effect * z_hum,
                    -0.65,
                    0.85,
                )
            )
            promo_mult = 1.0 + 1.45 * disc
            payday_mult = 1.0 + 0.11 * payday
            hol_mult = max(0.75, 1.0 - 0.08 * hol_cnt)
            # Tendencia suave de crescimento da loja (+8%/ano)
            t_idx = (ws - w_week["week_start"].iloc[0]).days / 365.0
            growth = 1.0 + 0.07 * t_idx

            mu = max(0.15, p.base_weekly_demand * season * climate_mult * promo_mult * payday_mult * hol_mult * growth)
            if p.intermittent_prob > 0 and rng.random() < p.intermittent_prob:
                qty = 0
            else:
                # Negative binomial via Gamma-Poisson para sobredispersao realista de varejo
                shape = 6.0 if p.base_weekly_demand >= 15 else 3.2
                lam = rng.gamma(shape=shape, scale=mu / shape)
                qty = int(rng.poisson(lam))

            # Simula 1.5% de picos de obra grande / anomalias
            is_obra_spike = False
            if rng.random() < 0.015:
                qty = int(qty + max(4, round(p.base_weekly_demand * rng.uniform(1.8, 3.0))))
                is_obra_spike = True

            sales_rows.append(
                {
                    "data_semana": ws.strftime("%Y-%m-%d"),
                    "codigo_sku": p.sku,
                    "descricao_produto": p.descricao,
                    "categoria": p.categoria,
                    "fornecedor": p.fornecedor,
                    "quantidade_vendida": qty,
                    "receita_brl": round(qty * unit_price, 2),
                    "preco_venda_unit": unit_price,
                    "custo_compra_unit": p.custo_brl,
                    "desconto_pct": disc,
                    "temp_mean_c": round(float(wr["temp_mean_c"]), 2),
                    "precip_sum_mm": round(float(wr["precip_sum_mm"]), 2),
                    "humidity_mean_pct": round(float(wr["humidity_mean_pct"]), 2),
                    "incc_di": round(float(wr["incc_di"]), 3),
                    "selic": round(float(wr["selic"]), 2),
                    "is_obra_spike_sim": is_obra_spike,
                    "is_simulated": True,
                }
            )
    df_sales = pd.DataFrame(sales_rows)

    # Cestas realistas de compra na loja de tintas (para Apriori + Grafo de Kits!)
    basket_templates = [
        (["TIN-001", "MAS-003", "MAS-001", "ACE-001", "ACE-004", "ACE-005"], 0.24),
        (["TIN-004", "MAS-001", "ACE-001", "ACE-002", "ACE-008", "ACE-004"], 0.22),
        (["TIN-011", "MAS-005", "ACE-003", "ACE-005", "ACE-004"], 0.14),
        (["IMP-001", "IMP-002", "MAS-004", "ACE-003", "ACE-006"], 0.11),
        (["TIN-008", "MAS-002", "MAS-004", "ACE-001", "ACE-009", "ACE-006"], 0.08),
        (["ESM-001", "SOL-001", "ACE-003", "ACE-005", "ACE-004"], 0.10),
        (["ESM-005", "ESM-006", "SOL-003", "ACE-001"], 0.05),
        (["BAS-001", "MAS-003", "ACE-001", "ACE-005", "ACE-007"], 0.06),
    ]
    baskets = []
    probs = [w for _, w in basket_templates]
    for tid in range(1, 2501):
        idx = int(rng.choice(len(basket_templates), p=probs))
        core_items = basket_templates[idx][0]
        chosen = [it for it in core_items if rng.random() < 0.78]
        if len(chosen) < 2:
            chosen = core_items[:2]
        if rng.random() < 0.25:
            extra = rng.choice(["ACE-010", "ACE-006", "SPR-001", "ACE-008", "SOL-001", "IMP-004"])
            if extra not in chosen:
                chosen.append(str(extra))
        for sku in chosen:
            baskets.append({"pedido_id": f"PDV-{tid:05d}", "codigo_sku": sku})
    df_baskets = pd.DataFrame(baskets)

    # Template limpo para o pai da cunhada preencher/exportar do ERP dele
    df_template = pd.DataFrame(
        [
            {
                "data_venda": "2026-11-02",
                "codigo_sku": "TIN-001",
                "descricao_produto": "Suvinil Fosco Branco Neve 18L",
                "categoria": "Tinta Acrilica 18L",
                "fornecedor": "BASF/Suvinil",
                "quantidade_vendida": 4,
                "preco_venda_unit": 449.90,
                "custo_compra_unit": 295.00,
                "estoque_atual": 12,
                "lote_minimo_compra": 6,
                "lead_time_medio_dias": 7,
                "dias_ate_vencimento": 540,
            },
            {
                "data_venda": "2026-11-03",
                "codigo_sku": "IMP-001",
                "descricao_produto": "Vedacit Vedapren Parede 18kg",
                "categoria": "Impermeabilizante",
                "fornecedor": "Vedacit",
                "quantidade_vendida": 2,
                "preco_venda_unit": 389.90,
                "custo_compra_unit": 245.00,
                "estoque_atual": 3,
                "lote_minimo_compra": 4,
                "lead_time_medio_dias": 9,
                "dias_ate_vencimento": 320,
            },
        ]
    )

    df_cat.to_csv(PILOT_DIR / "catalogo_loja_tintas_simulado.csv", index=False)
    df_sales.to_csv(PILOT_DIR / "vendas_semanais_tintas_simulado.csv", index=False)
    df_baskets.to_csv(PILOT_DIR / "cestas_pdv_tintas_simulado.csv", index=False)
    df_template.to_csv(PILOT_DIR / "TEMPLATE_EXPORTACAO_ERP_LOJA.csv", index=False)

    summary = {
        "status": "SIMULATED_PILOT_WITH_REAL_WEATHER_AND_BCB",
        "skus": len(df_cat),
        "weeks": int(w_week["week_start"].nunique()),
        "sales_rows": len(df_sales),
        "basket_orders": 2500,
        "basket_rows": len(df_baskets),
        "total_simulated_revenue_brl": round(float(df_sales["receita_brl"].sum()), 2),
        "climate_source": "REAL Open-Meteo Archive Natal/RN (2024-2026)",
        "macro_source": "REAL Banco Central SGS (INCC-DI 192, IPCA 433, Selic 4189)",
    }
    (METRICS_DIR / "pilot_store_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  [OK] Piloto Tintas: {len(df_cat)} SKUs | {len(df_sales):,} linhas semanais | 2.500 cestas PDV")
    return summary


if __name__ == "__main__":
    generate_pilot_paint_store()
