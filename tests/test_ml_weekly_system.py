"""
tests/test_ml_weekly_system.py - Suite exhaustiva 100% offline para el sistema de Machine Learning:
- Universo popular (acciones y ETFs) y muestreo aleatorio ($10,000 máx, <= 5 activos).
- Regla de 1 prueba por semana (Lun-Vie, 5 días).
- Venta automática ML, vigilancia continua post-venta y auditoría de acierto.
- Entrenamiento comparativo sin fuga temporal (Train / Val / Test cronológico).
- Recomendaciones para la siguiente semana (eventos pasados + expectativas futuras).
- Guardia de seguridad Paper-Only en AlpacaPaperBroker y órdenes simuladas con mocks.
- Exportaciones multi-formato (Excel 5 hojas, CSV UTF-8-sig, PDF y Markdown).
"""

from __future__ import annotations

import datetime
import io
from unittest.mock import MagicMock

import numpy as np
import openpyxl
import pandas as pd
import pytest

from src.db.ml_repository import (
    compute_aggregate_trials_kpis,
    get_all_weekly_trials_df,
    get_alpaca_paper_orders_df,
    get_latest_recommendations_df,
    get_ml_model_runs_df,
    get_surveillance_logs_df,
    get_trial_positions_df,
)
from src.db.repository import insert_daily_prices
from src.export.ml_export import (
    generate_ml_csv_report,
    generate_ml_excel_workbook,
    generate_ml_pdf_report,
    generate_next_week_markdown_digest,
)
from src.ml.features import (
    build_exit_timing_dataset,
    build_weekly_alpha_dataset,
    compute_daily_feature_panel,
    iso_week_code_from_date,
)
from src.ml.models import evaluate_auto_exit_decision, evaluate_post_sale_audit
from src.ml.universe import POPULAR_UNIVERSE, get_popular_universe, sample_random_weekly_picks
from src.ml.weekly_engine import WeeklyMLExperimentEngine
from src.trading.alpaca_paper import AlpacaPaperBroker


@pytest.fixture
def synthetic_ml_db(tmp_path):
    """Genera una base SQLite con ~18 semanas de precios sintéticos realistas para 8 activos populares."""
    db_file = tmp_path / "test_ml.db"
    rng = np.random.default_rng(2026)
    tickers = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "SPY", "QQQ", "XLE"]

    start_d = datetime.date(2026, 5, 4)  # Lunes
    bars = []
    for idx, tkr in enumerate(tickers):
        px = 120.0 + idx * 20.0
        for day_offset in range(18 * 7):
            d = start_d + datetime.timedelta(days=day_offset)
            if d.weekday() >= 5:
                continue
            shock = rng.normal(0.001, 0.018)
            o_px = px
            c_px = max(15.0, px * (1.0 + shock))
            h_px = max(o_px, c_px) * (1.0 + abs(rng.normal(0.005, 0.003)))
            l_px = min(o_px, c_px) * (1.0 - abs(rng.normal(0.005, 0.003)))
            bars.append(
                {
                    "ticker": tkr,
                    "date": d.isoformat(),
                    "open": round(o_px, 4),
                    "high": round(h_px, 4),
                    "low": round(l_px, 4),
                    "close": round(c_px, 4),
                    "volume": float(rng.integers(800_000, 5_000_000)),
                    "source": "ALPACA",
                }
            )
            px = c_px

    insert_daily_prices(bars, db_file)
    return db_file


def test_popular_universe_contains_stocks_and_etfs():
    stocks = get_popular_universe(include_stocks=True, include_etfs=False)
    etfs = get_popular_universe(include_stocks=False, include_etfs=True)
    eu_assets = get_popular_universe(market="EUROPE")
    alpaca_only = get_popular_universe(only_alpaca=True)
    assert len(stocks) >= 35
    assert len(etfs) >= 12
    assert len(eu_assets) >= 14
    assert all(a.currency == "EUR" and not a.alpaca_tradable for a in eu_assets)
    assert all(a.market == "US" and a.alpaca_tradable for a in alpaca_only)
    assert len(POPULAR_UNIVERSE) == len(stocks) + len(etfs)


def test_random_weekly_sampler_enforces_10k_and_max_5_assets():
    prices = {a.ticker: 135.50 + i * 7.25 for i, a in enumerate(POPULAR_UNIVERSE[:15])}

    # Probar tanto fraccional como acciones enteras
    for frac in (True, False):
        for seed in range(10):
            picks = sample_random_weekly_picks(
                available_prices=prices,
                budget_usd=10000.0,
                min_assets=2,
                max_assets=5,
                seed=seed,
                allow_fractional=frac,
            )
            assert 1 <= len(picks) <= 5
            total_inv = sum(p.invested_usd for p in picks)
            assert 0 < total_inv <= 10000.0
            if not frac:
                assert all(p.shares == int(p.shares) and p.shares >= 1 for p in picks)

    # Validar rechazos fuera de reglas (> $10,000 o > 5 activos)
    with pytest.raises(ValueError):
        sample_random_weekly_picks(prices, budget_usd=15000.0, max_assets=5)
    with pytest.raises(ValueError):
        sample_random_weekly_picks(prices, budget_usd=10000.0, max_assets=6)


def test_iso_week_monday_to_friday_bounds():
    w_code, mon, fri = iso_week_code_from_date("2026-12-16")  # Miércoles
    assert w_code == "2026-W51"
    assert mon == "2026-12-14"
    assert fri == "2026-12-18"
    assert datetime.date.fromisoformat(mon).weekday() == 0  # Lunes
    assert datetime.date.fromisoformat(fri).weekday() == 4  # Viernes


def test_post_sale_surveillance_audit_verdicts():
    # Caso 1: Vendida el miércoles en pico ($112), el viernes cae a $103 y sigue bajando a $101 -> ACERTADO_OPTIMO
    audit_opt = evaluate_post_sale_audit(
        entry_price=100.0,
        exit_price=112.0,
        exit_date="2026-10-07",
        friday_date="2026-10-09",
        friday_close_price=103.0,
        week_high_price=112.5,
        week_low_price=99.0,
        post_sale_bars=[
            {"date": "2026-10-08", "high": 108.0, "low": 104.0, "close": 105.0},
            {"date": "2026-10-09", "high": 105.5, "low": 102.0, "close": 103.0},
            {"date": "2026-10-12", "high": 103.0, "low": 100.5, "close": 101.0},
        ],
        shares=20.0,
    )
    assert audit_opt["was_exit_accurate"] == 1
    assert audit_opt["exit_verdict_label"] == "ACERTADO_OPTIMO"
    assert audit_opt["vs_friday_diff_usd"] == pytest.approx((112.0 - 103.0) * 20.0)
    assert audit_opt["avoided_drawdown_pct"] > 9.0

    # Caso 2: Vendida pronto a $102 (+2%), pero en vigilancia sube a $115 -> PREMATURO
    audit_prem = evaluate_post_sale_audit(
        entry_price=100.0,
        exit_price=102.0,
        exit_date="2026-10-06",
        friday_date="2026-10-09",
        friday_close_price=114.0,
        week_high_price=115.0,
        week_low_price=99.5,
        post_sale_bars=[
            {"date": "2026-10-07", "high": 108.0, "low": 102.0, "close": 107.5},
            {"date": "2026-10-08", "high": 112.0, "low": 107.0, "close": 111.0},
            {"date": "2026-10-09", "high": 115.0, "low": 110.5, "close": 114.0},
        ],
        shares=10.0,
    )
    assert audit_prem["was_exit_accurate"] == 0
    assert audit_prem["exit_verdict_label"] == "PREMATURO"
    assert audit_prem["missed_upside_pct"] > 10.0


def test_walk_forward_engine_and_ml_recommendations_end_to_end(synthetic_ml_db, tmp_path):
    bundle_path = tmp_path / "models" / "test_bundle.joblib"
    engine = WeeklyMLExperimentEngine(db_path=synthetic_ml_db, model_bundle_path=bundle_path)

    trial_ids = engine.run_walk_forward_weekly_trials(
        num_weeks=5,
        budget_usd=10000.0,
        max_assets=5,
        min_assets=3,
        base_seed=42,
    )
    assert len(trial_ids) == 5

    trials_df = get_all_weekly_trials_df(synthetic_ml_db)
    pos_df = get_trial_positions_df(db_path=synthetic_ml_db)
    surv_df = get_surveillance_logs_df(db_path=synthetic_ml_db)

    assert len(trials_df) == 5
    assert (trials_df["invested_usd"] <= 10000.01).all()
    assert (trials_df["num_assets"].between(1, 5)).all()
    assert not pos_df.empty
    # Comprobar que existen registros de vigilancia post-venta en la bitácora
    assert {"HOLDING", "AUTO_EXIT"}.issubset(set(surv_df["phase"].unique()))
    assert len(surv_df[surv_df["phase"].isin(["POST_SALE_WEEK", "POST_TRIAL_WATCH"])]) > 0

    # Entrenar modelos ML de producción y recomendaciones para la siguiente semana
    bundle, recs = engine.train_production_models_and_recommendations(
        ref_date=datetime.date(2026, 9, 13),
        fetch_external_expectations=False,
        fast_mode=True,
    )
    assert bundle_path.exists()
    assert bundle.exit_timing_model is not None
    assert bundle.weekly_return_model is not None

    runs_df = get_ml_model_runs_df(synthetic_ml_db)
    assert set(runs_df["task_type"].unique()) == {"EXIT_TIMING_CLF", "WEEKLY_RETURN_REG", "WEEKLY_WIN_CLF"}

    saved_recs = get_latest_recommendations_df(db_path=synthetic_ml_db)
    assert len(saved_recs) == 8
    top_picks = saved_recs[saved_recs["suggested_allocation_usd"] > 0]
    assert 1 <= len(top_picks) <= 5
    assert top_picks["suggested_allocation_usd"].sum() == pytest.approx(10000.0, abs=0.05)
    assert all(len(s) > 15 for s in top_picks["past_learning_summary"])
    assert all(len(s) > 15 for s in top_picks["future_expectation_summary"])

    # Verificar exportaciones cómodas (Excel, CSV, PDF, Markdown)
    kpis = compute_aggregate_trials_kpis(synthetic_ml_db)
    xlsx_bytes = generate_ml_excel_workbook(trials_df, pos_df, saved_recs, runs_df, kpis)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    assert set(wb.sheetnames) == {
        "Resumen_Conjunto",
        "Pruebas_Semanales",
        "Compras_Ventas_y_Vigilancia",
        "Invertir_Proxima_Semana",
        "Modelos_ML_Metricas",
    }

    csv_bytes = generate_ml_csv_report(pos_df, as_bytes=True)
    assert csv_bytes.startswith(b"\xef\xbb\xbf")

    pdf_bytes = generate_ml_pdf_report(trials_df, pos_df, saved_recs, kpis)
    assert pdf_bytes.startswith(b"%PDF-")

    md_text = generate_next_week_markdown_digest(trials_df, pos_df, saved_recs, runs_df, kpis)
    assert "Top 5 Acciones" in md_text


def test_alpaca_paper_safety_guardrail_blocks_live_endpoint(monkeypatch):
    """Garantiza que jamás pueda operarse contra el endpoint real de dinero real."""
    monkeypatch.setenv("API_KEY", "dummy_key")
    monkeypatch.setenv("SECRET_KEY", "dummy_secret")
    monkeypatch.setenv("ENDPOINT", "https://api.alpaca.markets/v2")

    broker = AlpacaPaperBroker(api_key="dummy_key", secret_key="dummy_secret")
    assert broker.is_configured is False
    with pytest.raises(PermissionError, match="paper-api.alpaca.markets"):
        broker._resolve_credentials()


def test_one_trial_per_week_and_mocked_alpaca_paper_lifecycle(synthetic_ml_db, tmp_path):
    """Verifica 1 prueba/semana, compra aleatoria en Alpaca Paper, auto-venta y vigilancia post-venta."""
    mock_broker = MagicMock()
    mock_broker.is_configured = True
    mock_broker.get_market_clock.return_value = {"is_open": True, "timestamp": "2026-09-14T10:00:00Z"}
    mock_broker.get_latest_prices_bulk.return_value = {
        "AAPL": 200.0,
        "MSFT": 400.0,
        "NVDA": 125.0,
        "SPY": 550.0,
        "QQQ": 475.0,
    }
    mock_broker.submit_paper_buy_order.side_effect = lambda symbol, qty, client_order_id=None: {
        "alpaca_order_id": f"buy-ord-{symbol}",
        "ticker": symbol,
        "side": "BUY",
        "qty": qty,
        "status": "FILLED",
        "filled_avg_price": mock_broker.get_latest_prices_bulk.return_value[symbol],
        "filled_qty": qty,
    }
    mock_broker.submit_paper_sell_order.side_effect = lambda symbol, qty, client_order_id=None: {
        "alpaca_order_id": f"sell-ord-{symbol}",
        "ticker": symbol,
        "side": "SELL",
        "qty": qty,
        "status": "FILLED",
        "filled_avg_price": mock_broker.get_latest_prices_bulk.return_value[symbol] * 1.06,
        "filled_qty": qty,
    }

    engine = WeeklyMLExperimentEngine(
        db_path=synthetic_ml_db,
        broker=mock_broker,
        model_bundle_path=tmp_path / "none.joblib",
    )

    # 1. Lanzar prueba el lunes 2026-09-14
    t1 = engine.launch_weekly_trial(
        target_date=datetime.date(2026, 9, 14),
        budget_usd=10000.0,
        min_assets=3,
        max_assets=4,
        seed=99,
        use_alpaca_paper=True,
    )
    assert t1["already_existed"] is False
    assert t1["week_code"] == "2026-W38"
    assert 3 <= t1["num_assets"] <= 4
    assert t1["invested_usd"] <= 10000.0

    # 2. Intentar lanzar otra prueba en la misma semana (miércoles 2026-09-16) -> bloqueado (1 por semana)
    t2 = engine.launch_weekly_trial(
        target_date=datetime.date(2026, 9, 16),
        budget_usd=10000.0,
        use_alpaca_paper=True,
    )
    assert t2["already_existed"] is True
    assert t2["trial_id"] == t1["trial_id"]

    # 3. Al llegar el viernes 2026-09-18 sin impulso de prórroga (-0.5%) -> cierre automático de abiertas y paso a vigilancia
    mock_broker.get_latest_prices_bulk.return_value = {
        "AAPL": 199.0,
        "MSFT": 398.0,
        "NVDA": 124.2,
        "SPY": 547.0,
        "QQQ": 472.5,
    }
    mon_fri = engine.monitor_active_trials_and_surveillance(as_of_date="2026-09-18", use_alpaca_paper=True)
    assert mon_fri["auto_sells"] == t1["num_assets"]

    # 4. El martes siguiente 2026-09-22 -> continúa vigilando las acciones ya vendidas
    mock_broker.get_latest_prices_bulk.return_value = {
        "AAPL": 205.0,
        "MSFT": 410.0,
        "NVDA": 128.0,
        "SPY": 570.0,
        "QQQ": 492.0,
    }
    mon_post = engine.monitor_active_trials_and_surveillance(as_of_date="2026-09-22", use_alpaca_paper=True)
    assert mon_post["post_sale_updates"] == t1["num_assets"]

    orders_df = get_alpaca_paper_orders_df(synthetic_ml_db)
    assert set(orders_df["side"].unique()) == {"BUY", "SELL"}
    assert len(orders_df) == t1["num_assets"] * 2


def test_european_eur_markets_in_ml_advisor_and_top5_email(tmp_path, monkeypatch):
    """Verifica que los activos europeos en EUR (€) entran en el ML y en el correo Top 5 acciones."""
    from unittest.mock import patch
    from src.db.ml_repository import get_top5_stocks_to_buy_df
    from src.db.repository import insert_daily_fx_rates
    from src.notifications.email_sender import build_top5_stocks_email_payload, send_top5_stocks_email

    db_file = tmp_path / "transatlantic.db"
    rng = np.random.default_rng(77)
    tickers = ["AAPL", "NVDA", "MSFT", "SPY", "ASML.AS", "SAP.DE", "ITX.MC", "SAN.MC", "EXSA.DE"]

    start_d = datetime.date(2026, 5, 4)
    bars = []
    for idx, tkr in enumerate(tickers):
        is_eu = tkr.endswith((".AS", ".DE", ".MC"))
        px = 80.0 + idx * 15.0
        for day_offset in range(16 * 7):
            d = start_d + datetime.timedelta(days=day_offset)
            if d.weekday() >= 5:
                continue
            ret = rng.normal(0.0015 if is_eu else 0.001, 0.014)
            c_px = max(10.0, px * (1.0 + ret))
            bars.append(
                {
                    "ticker": tkr,
                    "date": d.isoformat(),
                    "open": round(px, 2),
                    "high": round(max(px, c_px) * 1.005, 2),
                    "low": round(min(px, c_px) * 0.995, 2),
                    "close": round(c_px, 2),
                    "volume": 1_200_000.0,
                    "source": "YFINANCE" if is_eu else "ALPACA",
                }
            )
            px = c_px

    insert_daily_prices(bars, db_file)
    insert_daily_fx_rates(
        [{"currency_pair": "EURUSD=X", "date": "2026-08-21", "rate": 1.10, "from_currency": "EUR", "to_currency": "USD"}],
        db_file,
    )

    engine = WeeklyMLExperimentEngine(db_path=db_file, model_bundle_path=tmp_path / "eu_bundle.joblib")
    engine.run_walk_forward_weekly_trials(num_weeks=3, budget_usd=10000.0, max_assets=3, min_assets=2)
    engine.train_production_models_and_recommendations(fetch_external_expectations=False, fast_mode=True)

    # 1. Las pruebas Alpaca solo debieron comprar activos US operables en Alpaca
    pos_df = get_trial_positions_df(db_path=db_file)
    assert set(pos_df["ticker"].unique()).issubset({"AAPL", "NVDA", "MSFT", "SPY"})

    # 2. El recomendador sí incorpora Europa en € y elige exactamente 5 ACCIONES (STOCK), con presencia europea
    top5 = get_top5_stocks_to_buy_df(db_path=db_file)
    assert len(top5) == 5
    assert (top5["asset_type"] == "STOCK").all()
    assert (top5["market"] == "EUROPE").any()
    eu_in_top5 = top5[top5["market"] == "EUROPE"]
    assert (eu_in_top5["currency"] == "EUR").all()
    assert (eu_in_top5["alpaca_tradable"] == 0).all()

    # 3. Verificar generación de correo HTML + envío SMTP simulado
    payload = build_top5_stocks_email_payload(db_path=db_file, recipient_email="manuess05@gmail.com")
    assert payload["to"] == "manuess05@gmail.com"
    assert "&euro;" in payload["html_body"]
    assert "<table" in payload["html_body"]
    assert "Radar de Mercados Europeos" in payload["html_body"]

    monkeypatch.setenv("SMTP_USER", "sender@example.com")
    monkeypatch.setenv("SMTP_APP_PASSWORD", "app-secret-test")
    html_out = tmp_path / "email_preview.html"
    with patch("smtplib.SMTP") as mock_smtp:
        res = send_top5_stocks_email(
            db_path=db_file,
            recipient_email="manuess05@gmail.com",
            save_html_path=html_out,
            allow_gmail_cli=False,
        )
        assert res.sent is True
        assert res.method == "SMTP"
        assert html_out.exists()
        mock_smtp.return_value.__enter__.return_value.sendmail.assert_called_once()


def test_friday_carryover_parallel_portfolio_and_lot_isolation(synthetic_ml_db, tmp_path):
    """
    Verifica que:
    1. Al llegar el viernes, una acción fuerte pasa a la Cartera Paralela sin venderse en Alpaca Paper,
       calculando su fecha estimada de venta, precio objetivo y trailing stop dinámico.
    2. El simulacro de la siguiente semana mantiene intactos sus $10,000 USD de presupuesto.
    3. Si la siguiente semana también compra la misma acción, ambos lotes conviven aislados y
       la venta posterior de la Cartera Paralela vende exclusivamente la cantidad exacta de su lote.
    """
    from src.db.ml_repository import get_parallel_carryover_positions_df

    mock_broker = MagicMock()
    mock_broker.is_configured = True
    mock_broker.get_market_clock.return_value = {"is_open": True, "timestamp": "2026-09-14T10:00:00Z"}
    mock_broker.get_latest_prices_bulk.return_value = {
        "AAPL": 200.0,
        "NVDA": 100.0,
        "MSFT": 400.0,
    }
    mock_broker.submit_paper_buy_order.side_effect = lambda symbol, qty, client_order_id=None: {
        "alpaca_order_id": f"buy-{client_order_id}",
        "ticker": symbol,
        "side": "BUY",
        "qty": qty,
        "status": "FILLED",
        "filled_avg_price": mock_broker.get_latest_prices_bulk.return_value[symbol],
        "filled_qty": qty,
    }
    sell_calls = []

    def _record_sell(symbol, qty, client_order_id=None):
        sell_calls.append((symbol, float(qty), client_order_id))
        return {
            "alpaca_order_id": f"sell-{client_order_id}",
            "ticker": symbol,
            "side": "SELL",
            "qty": qty,
            "status": "FILLED",
            "filled_avg_price": mock_broker.get_latest_prices_bulk.return_value[symbol],
            "filled_qty": qty,
        }

    mock_broker.submit_paper_sell_order.side_effect = _record_sell

    engine = WeeklyMLExperimentEngine(
        db_path=synthetic_ml_db,
        broker=mock_broker,
        model_bundle_path=tmp_path / "no_bundle.joblib",
    )

    # 1. Semana 1 (Lun 2026-09-14 -> Vie 2026-09-18)
    w1 = engine.launch_weekly_trial(
        target_date=datetime.date(2026, 9, 14),
        budget_usd=10000.0,
        min_assets=2,
        max_assets=2,
        seed=7,
        use_alpaca_paper=True,
    )
    w1_pos = get_trial_positions_df(trial_id=w1["trial_id"], db_path=synthetic_ml_db)
    strong_tkr = str(w1_pos.iloc[0]["ticker"])
    weak_tkr = str(w1_pos.iloc[1]["ticker"])
    strong_entry = float(w1_pos.iloc[0]["entry_price"])
    strong_shares_w1 = float(w1_pos.iloc[0]["shares"])
    weak_entry = float(w1_pos.iloc[1]["entry_price"])

    # El viernes 2026-09-18: strong_tkr sube +8% cerca de máximos (califica para prórroga); weak_tkr cae -1%
    mock_broker.get_latest_prices_bulk.return_value = {
        "AAPL": 200.0,
        "NVDA": 100.0,
        "MSFT": 400.0,
        strong_tkr: round(strong_entry * 1.08, 2),
        weak_tkr: round(weak_entry * 0.99, 2),
    }
    mon_fri = engine.monitor_active_trials_and_surveillance(as_of_date="2026-09-18", use_alpaca_paper=True)
    assert mon_fri["carried_to_parallel"] == 1
    assert mon_fri["auto_sells"] == 1

    par_df = get_parallel_carryover_positions_df(db_path=synthetic_ml_db)
    assert len(par_df) == 1
    par_row = par_df.iloc[0]
    assert par_row["ticker"] == strong_tkr
    assert par_row["status"] == "HOLDING_PARALLEL"
    assert float(par_row["shares"]) == pytest.approx(strong_shares_w1)
    assert par_row["estimated_sell_date"] > "2026-09-18"
    assert float(par_row["estimated_target_sell_price"]) > float(par_row["current_price"])
    assert float(par_row["dynamic_trailing_stop_price"]) < float(par_row["current_price"])

    # Comprobar que strong_tkr NO se vendió el viernes en Alpaca Paper
    assert all(sym != strong_tkr for sym, _, _ in sell_calls)

    # 2. Semana 2 (Lun 2026-09-21): nuevo presupuesto completo de $10,000 USD e incluye también strong_tkr
    five_prices = {
        "AAPL": 200.0,
        "NVDA": 100.0,
        "MSFT": 400.0,
        "AMZN": 180.0,
        "META": 500.0,
    }
    five_prices[strong_tkr] = round(strong_entry * 1.08, 2)
    # Limitar exactamente a 5 activos incluyendo strong_tkr para garantizar coincidencia al pedir 5/5
    while len(five_prices) > 5:
        for k in list(five_prices.keys()):
            if k != strong_tkr:
                del five_prices[k]
                break
    mock_broker.get_latest_prices_bulk.return_value = five_prices

    w2_paper = engine.launch_weekly_trial(
        target_date=datetime.date(2026, 9, 21),
        budget_usd=10000.0,
        min_assets=5,
        max_assets=5,
        seed=7,
        use_alpaca_paper=True,
    )
    assert w2_paper["invested_usd"] > 9000.0  # Presupuesto de $10,000 intacto

    w2_pos = get_trial_positions_df(trial_id=w2_paper["trial_id"], db_path=synthetic_ml_db)
    overlap_pos = w2_pos[w2_pos["ticker"] == strong_tkr]
    assert not overlap_pos.empty
    assert "Coincidencia con Cartera Paralela" in str(overlap_pos.iloc[0]["exit_audit_summary"])

    # 3. Provocar caída bajo el trailing stop en la Cartera Paralela el martes 2026-09-22:
    # Debe vender EXCLUSIVAMENTE strong_shares_w1 del lote paralelo sin cerrar el lote nuevo de w2_paper
    drop_px = round(float(par_row["dynamic_trailing_stop_price"]) * 0.97, 2)
    mock_broker.get_latest_prices_bulk.return_value[strong_tkr] = drop_px
    mon_par = engine.monitor_active_trials_and_surveillance(as_of_date="2026-09-22", use_alpaca_paper=True)
    assert mon_par["parallel_sells"] == 1

    par_sells_for_strong = [(sym, q, cid) for sym, q, cid in sell_calls if sym == strong_tkr and str(cid).startswith("par-")]
    assert len(par_sells_for_strong) == 1
    assert par_sells_for_strong[0][1] == pytest.approx(strong_shares_w1)

    # El lote de la nueva semana sigue OPEN si no superó su propio stop desde su nuevo precio de entrada
    w2_pos_after = get_trial_positions_df(trial_id=w2_paper["trial_id"], db_path=synthetic_ml_db)
    assert w2_pos_after[w2_pos_after["ticker"] == strong_tkr].iloc[0]["shares"] == overlap_pos.iloc[0]["shares"]


