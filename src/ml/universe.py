"""
src/ml/universe.py - Universo curado transatlántico de Acciones Populares y ETFs líquidos:
- EE. UU. (USD $, operables en Alpaca Paper Trading).
- Europa (EUR €, bolsas de Madrid .MC, Fráncfort .DE, París .PA, Ámsterdam .AS y Milán .MI,
  incorporados en el motor de Machine Learning y recomendador aunque no coticen en Alpaca).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Literal, Optional
import numpy as np


@dataclass(frozen=True)
class PopularAsset:
    """Metadatos de una acción popular o ETF del universo ML (EE. UU. y Europa)."""
    ticker: str
    name: str
    asset_type: Literal["STOCK", "ETF"]
    sector: str
    category: str
    market: Literal["US", "EUROPE"] = "US"
    currency: Literal["USD", "EUR"] = "USD"
    country: str = "Estados Unidos"
    alpaca_tradable: bool = True


POPULAR_UNIVERSE: List[PopularAsset] = [
    # =========================================================================
    # 1. ACCIONES POPULARES EE. UU. (USD $, Operables en Alpaca Paper)
    # =========================================================================
    PopularAsset("AAPL", "Apple Inc.", "STOCK", "Tecnología", "Mega-Cap Tech"),
    PopularAsset("MSFT", "Microsoft Corporation", "STOCK", "Tecnología", "Mega-Cap Cloud & AI"),
    PopularAsset("NVDA", "NVIDIA Corporation", "STOCK", "Semiconductores", "AI & GPUs"),
    PopularAsset("AMZN", "Amazon.com Inc.", "STOCK", "Consumo / Cloud", "E-Commerce & AWS"),
    PopularAsset("GOOGL", "Alphabet Inc.", "STOCK", "Tecnología", "Search, Cloud & AI"),
    PopularAsset("META", "Meta Platforms Inc.", "STOCK", "Comunicación", "Social & AI"),
    PopularAsset("TSLA", "Tesla Inc.", "STOCK", "Automoción / Energía", "EV & Autonomía"),
    PopularAsset("AMD", "Advanced Micro Devices", "STOCK", "Semiconductores", "CPUs & AI Chips"),
    PopularAsset("NFLX", "Netflix Inc.", "STOCK", "Comunicación", "Streaming"),
    PopularAsset("AVGO", "Broadcom Inc.", "STOCK", "Semiconductores", "Networking & AI"),
    PopularAsset("CRM", "Salesforce Inc.", "STOCK", "Tecnología", "Enterprise SaaS"),
    PopularAsset("ORCL", "Oracle Corporation", "STOCK", "Tecnología", "Cloud Infrastructure"),
    PopularAsset("JPM", "JPMorgan Chase & Co.", "STOCK", "Finanzas", "Banca Global"),
    PopularAsset("V", "Visa Inc.", "STOCK", "Finanzas", "Pagos Digitales"),
    PopularAsset("MA", "Mastercard Inc.", "STOCK", "Finanzas", "Pagos Digitales"),
    PopularAsset("UNH", "UnitedHealth Group", "STOCK", "Salud", "Seguros y Salud"),
    PopularAsset("LLY", "Eli Lilly and Company", "STOCK", "Salud", "Biofarmacéutica"),
    PopularAsset("COST", "Costco Wholesale", "STOCK", "Consumo Básico", "Retail Membresía"),
    PopularAsset("WMT", "Walmart Inc.", "STOCK", "Consumo Básico", "Retail Global"),
    PopularAsset("HD", "The Home Depot Inc.", "STOCK", "Consumo Cíclico", "Hogar y Construcción"),
    PopularAsset("DIS", "The Walt Disney Company", "STOCK", "Comunicación", "Entretenimiento"),
    PopularAsset("UBER", "Uber Technologies Inc.", "STOCK", "Tecnología", "Movilidad y Delivery"),
    PopularAsset("PLTR", "Palantir Technologies", "STOCK", "Tecnología", "Data & Defense AI"),
    PopularAsset("TTWO", "Take-Two Interactive", "STOCK", "Comunicación", "Videojuegos"),
    PopularAsset("MDB", "MongoDB Inc.", "STOCK", "Tecnología", "Bases de Datos Cloud"),
    PopularAsset("KMI", "Kinder Morgan Inc.", "STOCK", "Energía", "Infraestructura Gas"),

    # =========================================================================
    # 2. ETFs POPULARES EE. UU. (USD $, Operables en Alpaca Paper)
    # =========================================================================
    PopularAsset("SPY", "SPDR S&P 500 ETF Trust", "ETF", "Índice Global US", "S&P 500 Large-Cap"),
    PopularAsset("QQQ", "Invesco QQQ Trust", "ETF", "Tecnología / Growth", "Nasdaq-100"),
    PopularAsset("DIA", "SPDR Dow Jones Industrial ETF", "ETF", "Índice Blue-Chip", "Dow Jones 30"),
    PopularAsset("IWM", "iShares Russell 2000 ETF", "ETF", "Small-Caps US", "Russell 2000"),
    PopularAsset("VTI", "Vanguard Total Stock Market ETF", "ETF", "Mercado Total US", "US Total Equity"),
    PopularAsset("XLK", "Technology Select Sector SPDR", "ETF", "Tecnología", "Sector Tech S&P"),
    PopularAsset("XLF", "Financial Select Sector SPDR", "ETF", "Finanzas", "Sector Financiero S&P"),
    PopularAsset("XLE", "Energy Select Sector SPDR", "ETF", "Energía", "Sector Energía S&P"),
    PopularAsset("XLV", "Health Care Select Sector SPDR", "ETF", "Salud", "Sector Salud S&P"),
    PopularAsset("XLY", "Consumer Discretionary SPDR", "ETF", "Consumo Cíclico", "Consumo Discrecional"),
    PopularAsset("SMH", "VanEck Semiconductor ETF", "ETF", "Semiconductores", "Líderes Semiconductores"),
    PopularAsset("GLD", "SPDR Gold Shares", "ETF", "Materias Primas", "Oro Físico"),
    PopularAsset("TLT", "iShares 20+ Year Treasury Bond ETF", "ETF", "Renta Fija", "Bonos Tesoro US 20+ Años"),
    PopularAsset("ARKK", "ARK Innovation ETF", "ETF", "Innovación Disruptiva", "Growth & Innovación"),

    # =========================================================================
    # 3. ACCIONES Y ETFs LÍDERES EUROPEOS (EUR €, Yahoo Finance — Fuera de Alpaca)
    # =========================================================================
    PopularAsset("ASML.AS", "ASML Holding N.V.", "STOCK", "Semiconductores", "Litografía EUV Europa", "EUROPE", "EUR", "Países Bajos", False),
    PopularAsset("SAP.DE", "SAP SE", "STOCK", "Tecnología", "Enterprise Cloud Europa", "EUROPE", "EUR", "Alemania", False),
    PopularAsset("SIE.DE", "Siemens AG", "STOCK", "Industria", "Automatización e Industria", "EUROPE", "EUR", "Alemania", False),
    PopularAsset("ALV.DE", "Allianz SE", "STOCK", "Finanzas", "Seguros y Gestión Activos", "EUROPE", "EUR", "Alemania", False),
    PopularAsset("ITX.MC", "Industria de Diseño Textil (Inditex)", "STOCK", "Consumo Cíclico", "Moda Global IBEX 35", "EUROPE", "EUR", "España", False),
    PopularAsset("SAN.MC", "Banco Santander S.A.", "STOCK", "Finanzas", "Banca Internacional IBEX 35", "EUROPE", "EUR", "España", False),
    PopularAsset("BBVA.MC", "Banco Bilbao Vizcaya Argentaria", "STOCK", "Finanzas", "Banca Global IBEX 35", "EUROPE", "EUR", "España", False),
    PopularAsset("IBE.MC", "Iberdrola S.A.", "STOCK", "Energía", "Renovables y Redes IBEX 35", "EUROPE", "EUR", "España", False),
    PopularAsset("MC.PA", "LVMH Moët Hennessy Louis Vuitton", "STOCK", "Consumo Cíclico", "Lujo Global CAC 40", "EUROPE", "EUR", "Francia", False),
    PopularAsset("TTE.PA", "TotalEnergies SE", "STOCK", "Energía", "Energía Integrada CAC 40", "EUROPE", "EUR", "Francia", False),
    PopularAsset("AIR.PA", "Airbus SE", "STOCK", "Industria", "Aeroespacial y Defensa", "EUROPE", "EUR", "Francia", False),
    PopularAsset("OR.PA", "L'Oréal S.A.", "STOCK", "Consumo Básico", "Cosmética Global CAC 40", "EUROPE", "EUR", "Francia", False),
    PopularAsset("ENEL.MI", "Enel S.p.A.", "STOCK", "Energía", "Utilities Europa FTSE MIB", "EUROPE", "EUR", "Italia", False),
    PopularAsset("UCG.MI", "UniCredit S.p.A.", "STOCK", "Finanzas", "Banca Europea FTSE MIB", "EUROPE", "EUR", "Italia", False),
    PopularAsset("EXSA.DE", "iShares STOXX Europe 600 UCITS ETF", "ETF", "Índice Global Europa", "STOXX Europe 600 (€)", "EUROPE", "EUR", "Alemania", False),
    PopularAsset("EXS1.DE", "iShares Core DAX UCITS ETF", "ETF", "Índice Blue-Chip Europa", "DAX 40 Alemania (€)", "EUROPE", "EUR", "Alemania", False),
]

UNIVERSE_BY_TICKER: Dict[str, PopularAsset] = {a.ticker: a for a in POPULAR_UNIVERSE}
BENCHMARK_TICKER: str = "SPY"
EUROPE_BENCHMARK_TICKER: str = "EXSA.DE"


def get_popular_universe(
    include_stocks: bool = True,
    include_etfs: bool = True,
    market: Optional[Literal["US", "EUROPE"]] = None,
    only_alpaca: bool = False,
) -> List[PopularAsset]:
    """Devuelve la lista filtrada de activos populares (EE. UU. y/o Europa)."""
    result = []
    for asset in POPULAR_UNIVERSE:
        if only_alpaca and not asset.alpaca_tradable:
            continue
        if market and asset.market != market:
            continue
        if asset.asset_type == "STOCK" and include_stocks:
            result.append(asset)
        elif asset.asset_type == "ETF" and include_etfs:
            result.append(asset)
    return result


def get_asset_metadata(ticker: str) -> PopularAsset:
    """Obtiene los metadatos de un ticker popular (con detección automática US vs Europa)."""
    t = ticker.strip().upper()
    if t in UNIVERSE_BY_TICKER:
        return UNIVERSE_BY_TICKER[t]
    is_eu = t.endswith((".MC", ".DE", ".AS", ".PA", ".MI", ".SW"))
    return PopularAsset(
        ticker=t,
        name=t,
        asset_type="ETF" if t in {"SPY", "QQQ", "IWM", "DIA", "VTI", "EXSA.DE", "EXS1.DE"} else "STOCK",
        sector="General",
        category="European Market (€)" if is_eu else "US Market ($)",
        market="EUROPE" if is_eu else "US",
        currency="EUR" if is_eu else "USD",
        country="Europa" if is_eu else "Estados Unidos",
        alpaca_tradable=not is_eu,
    )


@dataclass
class RandomAllocationPick:
    """Resultado de asignación aleatoria para un activo dentro de una prueba semanal."""
    asset: PopularAsset
    target_weight_pct: float
    allocated_budget_usd: float
    entry_price: float
    shares: float
    invested_usd: float


def sample_random_weekly_picks(
    available_prices: Dict[str, float],
    budget_usd: float = 10000.0,
    min_assets: int = 3,
    max_assets: int = 5,
    seed: Optional[int] = None,
    allow_fractional: bool = True,
    equal_weight: bool = False,
    only_alpaca_tradable: bool = False,
) -> List[RandomAllocationPick]:
    """
    Selecciona aleatoriamente entre `min_assets` y `max_assets` (máx estricto 5)
    acciones populares o ETFs con precio válido y reparte un presupuesto máximo
    de `budget_usd` (por defecto 10.000 $).

    Si `only_alpaca_tradable=True`, filtra exclusivamente activos operables en Alpaca Paper.
    """
    if budget_usd <= 0 or budget_usd > 10000.01:
        raise ValueError(f"El presupuesto por prueba debe estar entre (0, 10000] USD. Recibido: {budget_usd}")
    if max_assets < 1 or max_assets > 5:
        raise ValueError(f"El máximo de activos permitido por prueba es 5. Recibido: {max_assets}")
    if min_assets < 1 or min_assets > max_assets:
        min_assets = max(1, min(min_assets, max_assets))

    eligible = [
        a for a in POPULAR_UNIVERSE
        if (not only_alpaca_tradable or a.alpaca_tradable)
        and a.ticker in available_prices
        and available_prices[a.ticker] is not None
        and available_prices[a.ticker] > 0
    ]
    if not eligible:
        raise ValueError("No hay activos elegibles con precios positivos disponibles para muestrear.")

    rng = np.random.default_rng(seed)
    upper_k = min(max_assets, len(eligible))
    lower_k = min(min_assets, upper_k)
    k = int(rng.integers(lower_k, upper_k + 1))

    chosen_indices = rng.choice(len(eligible), size=k, replace=False)
    chosen_assets = [eligible[int(i)] for i in chosen_indices]

    if equal_weight or k == 1:
        weights = np.full(k, 1.0 / k, dtype=float)
    else:
        raw_w = rng.dirichlet(np.full(k, 2.5))
        clipped = np.clip(raw_w, 0.10, 0.60)
        weights = clipped / clipped.sum()

    picks: List[RandomAllocationPick] = []
    for asset, w in zip(chosen_assets, weights):
        px = float(available_prices[asset.ticker])
        alloc_usd = round(float(budget_usd * w), 2)

        if allow_fractional:
            shares = math.floor((alloc_usd / px) * 10000.0) / 10000.0
        else:
            shares = float(math.floor(alloc_usd / px))

        invested = round(shares * px, 2)
        picks.append(
            RandomAllocationPick(
                asset=asset,
                target_weight_pct=round(float(w * 100.0), 2),
                allocated_budget_usd=alloc_usd,
                entry_price=round(px, 4),
                shares=shares,
                invested_usd=invested,
            )
        )

    if not allow_fractional:
        spent = sum(p.invested_usd for p in picks)
        remaining = round(budget_usd - spent, 2)
        for p in sorted(picks, key=lambda x: x.entry_price):
            if p.shares == 0 and p.entry_price <= remaining:
                p.shares = 1.0
                p.invested_usd = round(p.entry_price, 2)
                remaining = round(remaining - p.invested_usd, 2)
        picks = [p for p in picks if p.shares > 0]
        if picks:
            for p in sorted(picks, key=lambda x: x.target_weight_pct, reverse=True):
                while p.entry_price <= remaining:
                    p.shares += 1.0
                    p.invested_usd = round(p.shares * p.entry_price, 2)
                    remaining = round(budget_usd - sum(x.invested_usd for x in picks), 2)
                    break

    total_inv = round(sum(p.invested_usd for p in picks), 2)
    if total_inv > budget_usd and picks:
        excess = total_inv - budget_usd
        largest = max(picks, key=lambda x: x.invested_usd)
        if allow_fractional:
            reduce_shares = math.ceil((excess / largest.entry_price) * 10000.0) / 10000.0
            largest.shares = max(0.0, round(largest.shares - reduce_shares, 4))
        else:
            largest.shares = max(0.0, largest.shares - 1.0)
        largest.invested_usd = round(largest.shares * largest.entry_price, 2)
        picks = [p for p in picks if p.shares > 0]

    final_inv = sum(p.invested_usd for p in picks)
    if final_inv > 0:
        for p in picks:
            p.target_weight_pct = round((p.invested_usd / final_inv) * 100.0, 2)

    return picks
