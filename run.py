"""
run.py - Punto de entrada único para el Laboratorio de Machine Learning & Trading Semanal (Alpaca Paper).

Modos de uso:
    python run.py               -> Arranca el Dashboard Web interactivo en Streamlit (http://localhost:8501)
    python run.py --monitor     -> Ejecuta un ciclo automático de venta ML y vigilancia post-venta
    python run.py --bootstrap   -> Inicializa histórico IEX, pruebas Walk-Forward, modelos ML y prueba Paper
"""

from __future__ import annotations

import sys


def main() -> int:
    if any(flag in sys.argv for flag in ("--monitor", "--bootstrap", "--send-email")):
        from scripts.run_weekly_cycle import main as run_cli
        return run_cli()

    from streamlit.web import cli as stcli
    sys.argv = ["streamlit", "run", "src/dashboard/app.py"]
    return stcli.main()


if __name__ == "__main__":
    sys.exit(main())
