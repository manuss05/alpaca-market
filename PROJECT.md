# Project: Alpaca ML Weekly Lab — Autonomous Weekly Paper-Trading & ML Advisor

## Architecture

El proyecto ha sido reconvertido en un laboratorio autónomo de **Machine Learning para inversión semanal con dinero simulado (Alpaca Paper Trading)** construido 100% en Python y SQLite.

```
┌────────────────────────────────────────────────────────────────────────────┐
│            Alpaca Market Data v2 (IEX) + Alpaca Paper Trading              │
│       (40 Acciones Populares & ETFs US | Dinero 100% Simulado Paper)       │
└───────────────────┬────────────────────────────────────┬───────────────────┘
                    │ (Descarga masiva incremental)      │ (Órdenes BUY/SELL Paper)
                    ▼                                    ▼
┌───────────────────────────────────────┐    ┌───────────────────────────────┐
│     SQLite ML & Market Database       │◄───┤  WeeklyMLExperimentEngine     │
│  • daily_prices / assets              │    │  • 1 prueba/semana (Lun-Vie)  │
│  • weekly_trials ($10k, <=5 activos)  │    │  • Selección aleatoria <=5    │
│  • trial_positions (auditoría)        │    │  • Auto-venta ExitTimingModel │
│  • position_surveillance_logs         │    │  • Vigilancia Post-Venta (+5d)│
│  • ml_model_runs / recommendations    │    └───────────────┬───────────────┘
│  • alpaca_paper_orders                │                    │
└───────────────────┬───────────────────┘                    │ (Feedback Loop)
                    │                                        ▼
                    │                        ┌───────────────────────────────┐
                    ├───────────────────────►│   Pipeline ML Sin Fuga (60/20/20)
                    │                        │  • ExitTimingModel (CLF)      │
                    │                        │  • WeeklyReturnModel (REG)    │
                    │                        │  • WeeklyWinModel (CLF)       │
                    │                        │  • Next-Week Advisor (Pasado  │
                    │                        │    45% + Futuro 55%)          │
                    │                        └───────────────┬───────────────┘
                    ▼                                        ▼
┌───────────────────────────────────────┐    ┌───────────────────────────────┐
│   Dashboard Web Streamlit (6 Vistas)  │    │  Exportaciones & Notebook ML  │
│  • Visión Conjunto                    │    │  • Excel 5 hojas (.xlsx)      │
│  • Detalle por Prueba & Vigilancia    │    │  • CSV UTF-8-sig (.csv)       │
│  • Invertir Próxima Semana (IA)       │    │  • Informe PDF (.pdf)         │
│  • Modelos ML y Métricas              │    │  • Resumen Markdown (.md)     │
│  • Alpaca Paper & Exportación         │    │  • Notebook Narrativo (.ipynb)│
└───────────────────────────────────────┘    └───────────────────────────────┘
```
