"""
scripts/run_weekly_cycle.py - CLI de Inicialización, Entrenamiento Walk-Forward,
Operativa Semanal en Alpaca Paper Trading, Vigilancia Post-Venta y Exportación de Informes.

Modos de uso:
  python scripts/run_weekly_cycle.py --bootstrap
      Descarga datos históricos reales de Alpaca IEX (40 acciones/ETFs populares),
      ejecuta 24 semanas de pruebas Walk-Forward (Lun-Vie, $10,000, máx 5 activos),
      entrena los modelos ML de producción, genera recomendaciones para la próxima semana,
      lanza la prueba semanal en vivo en la cuenta Paper de Alpaca y exporta todos los informes.

  python scripts/run_weekly_cycle.py --monitor
      Ejecuta un ciclo ligero de vigilancia: revisa posiciones abiertas para vender
      automáticamente cuando el modelo ML lo considere acertado y actualiza la vigilancia
      post-venta de las acciones ya vendidas.
"""

from __future__ import annotations

import argparse
import datetime
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.db.ml_repository import (
    compute_aggregate_trials_kpis,
    compute_parallel_portfolio_kpis,
    get_all_weekly_trials_df,
    get_latest_recommendations_df,
    get_ml_model_runs_df,
    get_parallel_carryover_positions_df,
    get_trial_positions_df,
)
from src.export.ml_export import (
    generate_ml_csv_report,
    generate_ml_excel_workbook,
    generate_ml_pdf_report,
    generate_next_week_markdown_digest,
)
from src.ml.weekly_engine import WeeklyMLExperimentEngine
from src.notifications.email_sender import build_top5_stocks_email_payload, send_top5_stocks_email


def export_all_saved_reports(db_path: str, reports_dir: Path) -> None:
    """Guarda en `reports/` todos los formatos cómodos de revisión (Excel, CSV, PDF, Markdown)."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    trials_df = get_all_weekly_trials_df(db_path)
    positions_df = get_trial_positions_df(db_path=db_path)
    recs_df = get_latest_recommendations_df(db_path=db_path)
    models_df = get_ml_model_runs_df(db_path)
    parallel_df = get_parallel_carryover_positions_df(db_path=db_path)
    kpis = compute_aggregate_trials_kpis(db_path)

    xlsx_bytes = generate_ml_excel_workbook(trials_df, positions_df, recs_df, models_df, kpis, parallel_df=parallel_df)
    (reports_dir / "historial_pruebas_ml.xlsx").write_bytes(xlsx_bytes)

    csv_bytes = generate_ml_csv_report(positions_df, as_bytes=True)
    (reports_dir / "operaciones_y_vigilancia.csv").write_bytes(csv_bytes)

    pdf_bytes = generate_ml_pdf_report(trials_df, positions_df, recs_df, kpis)
    (reports_dir / "informe_ejecutivo_ml.pdf").write_bytes(pdf_bytes)

    md_text = generate_next_week_markdown_digest(trials_df, positions_df, recs_df, models_df, kpis)
    (reports_dir / "resumen_proxima_semana.md").write_text(md_text, encoding="utf-8")

    try:
        email_payload = build_top5_stocks_email_payload(db_path=db_path)
        (reports_dir / "email_top5_acciones.html").write_text(email_payload["html_body"], encoding="utf-8")
    except Exception:
        pass


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Orquestador del Laboratorio ML Semanal en Alpaca Paper")
    parser.add_argument("--db", default="data/portfolio.db", help="Ruta a la base de datos SQLite")
    parser.add_argument("--bootstrap", action="store_true", help="Ejecutar sincronización histórica, walk-forward, ML y prueba Paper activa")
    parser.add_argument("--monitor", action="store_true", help="Ejecutar ciclo de vigilancia, venta automática y post-venta")
    parser.add_argument("--weeks", type=int, default=24, help="Número de semanas históricas Walk-Forward a simular")
    parser.add_argument("--no-paper-orders", action="store_true", help="No enviar órdenes reales a Alpaca Paper (solo simulación local)")
    parser.add_argument("--send-email", action="store_true", help="Enviar por correo el resumen de las 5 acciones recomendadas")
    parser.add_argument("--email-to", default=None, help="Correo destinatario opcional (por defecto EMAIL_TO o manuess05@gmail.com)")
    args = parser.parse_args()

    db_path = str(PROJECT_ROOT / args.db) if not os.path.isabs(args.db) else args.db
    engine = WeeklyMLExperimentEngine(db_path=db_path)

    print("=" * 78)
    print("🧠 ALPACA MARKET — LABORATORIO DE MACHINE LEARNING & PRUEBAS SEMANALES")
    print("=" * 78)

    use_paper = not args.no_paper_orders
    if engine.broker.is_configured:
        try:
            acct = engine.broker.get_account_summary()
            clk = engine.broker.get_market_clock()
            print(
                f"✅ Cuenta Alpaca Paper activa: Estado={acct['status']} | Efectivo simulado=${acct['cash']:,.2f} | "
                f"Equity=${acct['equity']:,.2f} | Mercado Abierto={clk['is_open']}"
            )
        except Exception as e:
            print(f"⚠️ Aviso al consultar cuenta Alpaca Paper: {e}")

    run_full_bootstrap = args.bootstrap or (not args.monitor and not args.send_email)
    if run_full_bootstrap:
        print("\n[1/5] 🌐 Sincronizando histórico diario IEX de 40 acciones populares y ETFs...")
        added = engine.sync_universe_historical_data(start_date="2024-06-01")
        print(f"      Barras diarias sincronizadas/añadidas en SQLite: {added}")

        print(f"\n[2/5] 🔄 Ejecutando {args.weeks} pruebas semanales Walk-Forward (Lun-Vie, $10,000, máx 5 activos)...")
        t_ids = engine.run_walk_forward_weekly_trials(num_weeks=args.weeks, budget_usd=10000.0, max_assets=5)
        print(f"      Pruebas semanales Walk-Forward procesadas y auditadas: {len(t_ids)}")

        print("\n[3/5] 🧪 Entrenando modelos ML de producción y generando recomendaciones para la próxima semana...")
        bundle, recs = engine.train_production_models_and_recommendations(
            fetch_external_expectations=True,
            fast_mode=False,
        )
        print(f"      Bundle ML guardado ({bundle.version}) | Activos clasificados próxima semana: {len(recs)}")

        print("\n[4/5] 🎲 Lanzando/verificando prueba semanal en vivo con dinero simulado (Alpaca Paper)...")
        live_trial = engine.launch_weekly_trial(
            budget_usd=10000.0,
            min_assets=4,
            max_assets=5,
            use_alpaca_paper=use_paper,
            force_replace=False,
        )
        print(
            f"      Semana {live_trial['week_code']} ({live_trial['monday_date']} -> {live_trial['friday_date']}) | "
            f"Modo={live_trial['execution_mode']} | Estado={live_trial['status']} | "
            f"Invertido=${live_trial['invested_usd']:,.2f}"
        )

    print("\n[5/5] 👁️ Sincronizando cotizaciones del día, vigilando posiciones y exportando informes...")
    if not run_full_bootstrap:
        added_today = engine.sync_universe_historical_data(start_date="2024-06-01", refresh_today=True)
        print(f"      Cotizaciones incrementales actualizadas hoy: {added_today}")
    mon = engine.monitor_active_trials_and_surveillance(use_alpaca_paper=use_paper)
    print(f"      Vigilancia completada: {mon}")

    reports_dir = PROJECT_ROOT / "reports"
    export_all_saved_reports(db_path, reports_dir)

    if args.send_email:
        print("\n[EMAIL] 📧 Enviando resumen de las 5 acciones recomendadas al correo...")
        mail_res = send_top5_stocks_email(
            db_path=db_path,
            recipient_email=args.email_to,
            save_html_path=reports_dir / "email_top5_acciones.html",
        )
        print(f"      Estado envío ({mail_res.method}): {mail_res.message}")

    kpis = compute_aggregate_trials_kpis(db_path)
    p_kpis = compute_parallel_portfolio_kpis(db_path)
    print("\n" + "=" * 78)
    print("📊 RESUMEN CONSOLIDADO:")
    print(f" • Pruebas totales:          {kpis['total_trials']} ({kpis['completed_trials']} completadas, {kpis['active_trials']} activa)")
    print(f" • P&L Neto Auto-Venta ML:   ${kpis['cumulative_pnl_usd']:+,.2f} USD")
    print(f" • Alpha Salida Automática:  ${kpis['ml_exit_alpha_usd']:+,.2f} USD (vs mantener hasta viernes)")
    print(f" • Cartera Paralela:         {p_kpis['active_holding']} abierta(s) / {p_kpis['total_carried']} total | Extra vs Viernes: ${p_kpis['extra_pnl_vs_friday_usd']:+,.2f} USD")
    print(f" • Precisión Ventas ML:      {kpis['exit_accuracy_pct']:.1f}% momentos acertados en vigilancia post-venta")
    print(f" • Informes guardados en:    {reports_dir}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
