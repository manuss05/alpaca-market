"""
scripts/verify_real_integration.py - Verificación de integración en vivo con APIs reales.

Descarga datos reales utilizando el archivo .env existente:
- Acciones de EE. UU. vía Alpaca Market Data (IEX)
- Acciones europeas vía Yahoo Finance (yfinance)
- Tipos de cambio de divisas hacia EUR
Persiste los datos descargados en SQLite (data/real_verification.db) y genera un informe de validación.
"""

from __future__ import annotations

import datetime
import os
import sys
from pathlib import Path

# Agregar directorio raíz al PYTHONPATH
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.db.repository import get_connection, save_assets, save_transactions
from src.market.alpaca import AlpacaClient
from src.market.fx import FXEngine
from src.market.sync import sync_market_data
from src.market.yfinance import YFinanceClient
from src.portfolio.models import AssetInfo, Transaction
from src.portfolio.sql_engine import calculate_portfolio_summary_kpis, get_portfolio_positions


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print("=" * 70)
    print("🚀 SCRIPT DE VERIFICACIÓN DE INTEGRACIÓN REAL DE MERCADO")
    print("=" * 70)

    db_path = PROJECT_ROOT / "data" / "real_verification.db"
    if db_path.exists():
        try:
            os.remove(db_path)
        except Exception:
            pass

    conn = get_connection(db_path)
    print(f"📁 Base de datos de verificación creada: {db_path}")

    # 1. Definir activos para la prueba real
    sample_assets = [
        AssetInfo(
            ticker="AAPL",
            name="Apple Inc.",
            market="US",
            currency="USD",
            country="Estados Unidos",
            sector="Tecnología",
        ),
        AssetInfo(
            ticker="BBVA.MC",
            name="Banco Bilbao Vizcaya Argentaria",
            market="EUROPE",
            currency="EUR",
            country="España",
            sector="Financiero",
        ),
    ]
    save_assets(sample_assets, conn)

    # 2. Transacciones simuladas para los activos reales
    today = datetime.date.today()
    d1 = (today - datetime.timedelta(days=20)).isoformat()
    d2 = (today - datetime.timedelta(days=15)).isoformat()

    sample_txs = [
        Transaction(
            id=None,
            date=d1,
            ticker="AAPL",
            trans_type="COMPRA",
            quantity=10.0,
            price=220.0,
            commission=2.0,
            currency="USD",
            notes="Compra de verificación real AAPL",
        ),
        Transaction(
            id=None,
            date=d2,
            ticker="BBVA.MC",
            trans_type="COMPRA",
            quantity=100.0,
            price=9.50,
            commission=5.0,
            currency="EUR",
            notes="Compra de verificación real BBVA",
        ),
    ]
    save_transactions(sample_txs, conn)
    print(f"✅ Registrados {len(sample_assets)} activos y {len(sample_txs)} transacciones.")

    # 3. Inicializar clientes de mercado
    print("\n🌐 Conectando con servicios de datos de mercado...")
    alpaca = AlpacaClient()
    yfinance = YFinanceClient()
    fx = FXEngine()

    is_alpaca_configured = bool(os.getenv("API_KEY") or os.getenv("APCA_API_KEY_ID"))
    print(f" - Alpaca Client: {'Configurado con credenciales en .env' if is_alpaca_configured else 'Sin credenciales en .env'}")
    print(f" - Yahoo Finance Client: Disponible (Público y Gratuito)")
    print(f" - FX Engine: Disponible (BCE / Yahoo Finance)")

    # 4. Sincronizar datos reales
    print("\n⏳ Sincronizando cotizaciones históricas y tipos de cambio...")
    report = sync_market_data(
        db_path=db_path,
        alpaca_client=alpaca,
        yfinance_client=yfinance,
        fx_engine=fx,
    )
    print(report.summary())

    # 5. Consultar y verificar posiciones calculadas en SQL
    print("\n📊 Calculando valoración y rentabilidades en SQLite...")
    positions = get_portfolio_positions(db_path)
    kpis = calculate_portfolio_summary_kpis(positions)

    print("\n" + "=" * 70)
    print("RESULTADOS DE LA VALORACIÓN EN TIEMPO REAL:")
    print("=" * 70)
    print(f"Valor Total Cartera:   {kpis.get('total_value_eur', 0.0):>12,.2f} €")
    print(f"Capital Invertido:     {kpis.get('invested_capital_eur', 0.0):>12,.2f} €")
    print(f"P&L Latente Total:     {kpis.get('latent_pnl_eur', 0.0):>12,.2f} €")
    print(f"Rentabilidad Total:    {kpis.get('total_return_pct', 0.0):>12.2f} %")
    print("-" * 70)
    for _, row in positions.iterrows():
        print(
            f"• {row['ticker']:<8} | {row['shares']:>5.0f} acc | "
            f"Precio: {row['last_price_currency']:>7.2f} {row['currency']} | "
            f"Valor: {row['market_value_eur']:>9.2f} € | "
            f"P&L: {row['latent_pnl_eur']:>+8.2f} € ({row['latent_pnl_pct']:>+6.2f}%)"
        )
    print("=" * 70)

    # 6. Generar informe en disco
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    report_file = reports_dir / "real_integration_report.md"

    with open(report_file, "w", encoding="utf-8") as f:
        f.write("# Informe de Verificación de Integración Real\n\n")
        f.write(f"- **Fecha de ejecución:** {datetime.datetime.now().isoformat()}\n")
        f.write(f"- **Alpaca disponible:** `{is_alpaca_configured}`\n")
        f.write(f"- **Activos procesados:** {', '.join(report.updated_tickers) if report.updated_tickers else 'Ninguno'}\n")
        f.write(f"- **Total registros de precios:** {report.total_records_added}\n")
        f.write(f"- **Valor total cartera:** {kpis.get('total_value_eur', 0.0):,.2f} €\n")
        f.write(f"- **P&L Latente:** {kpis.get('latent_pnl_eur', 0.0):,.2f} € ({kpis.get('total_return_pct', 0.0):.2f}%)\n")
        if report.warnings:
            f.write("\n### Advertencias registradas\n")
            for w in report.warnings:
                f.write(f"- {w}\n")

    print(f"\n📄 Informe exportado en: {report_file}")
    print("✅ Verificación completada con éxito.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
