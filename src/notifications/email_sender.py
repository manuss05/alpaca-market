"""
src/notifications/email_sender.py - Generador y despachador de correo electrónico (HTML con CSS
en línea compatible con Gmail + texto plano) con el resumen de las 5 acciones recomendadas para
comprar, integrando mercados de EE. UU. ($) y mercados europeos en Euros (€).

Soporta envío mediante:
1. SMTP estándar configurando `SMTP_USER` y `SMTP_APP_PASSWORD` en `.env` (ideal para tareas desatendidas).
2. Integración con el CLI `gmail` de Google Workspace si la sesión OAuth está activa.
3. Guardado automático de vista previa en `reports/email_top5_acciones.html`.
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
import html
import os
from pathlib import Path
import shutil
import smtplib
import subprocess
import tempfile
from typing import Any, Dict, Optional, Union

import pandas as pd

from src.db.ml_repository import (
    compute_aggregate_trials_kpis,
    get_latest_recommendations_df,
    get_top5_stocks_to_buy_df,
)

DEFAULT_RECIPIENT_EMAIL = ""


@dataclass
class EmailDeliveryResult:
    """Resultado estructurado de la generación y envío del correo semanal Top 5."""
    sent: bool
    is_draft: bool
    method: str
    recipient: str
    subject: str
    html_path: str
    message: str


def resolve_recipient_email(explicit_to: Optional[str] = None) -> str:
    """Resuelve el destinatario desde argumento explícito, variables `.env` o correo principal."""
    if explicit_to and explicit_to.strip():
        return explicit_to.strip()
    try:
        from dotenv import find_dotenv, load_dotenv
        load_dotenv(find_dotenv())
    except Exception:
        pass
    env_to = os.getenv("EMAIL_TO") or os.getenv("RECIPIENT_EMAIL") or os.getenv("SMTP_USER")
    if env_to and env_to.strip():
        return env_to.strip()
    return DEFAULT_RECIPIENT_EMAIL


def build_top5_stocks_email_payload(
    db_path: Union[str, Path] = "data/portfolio.db",
    recipient_email: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Construye el asunto, cuerpo HTML (con CSS inline apto para Gmail) y cuerpo en texto plano
    con las 5 acciones que se deberían comprar en la próxima semana + panorama europeo en €.
    """
    recipient = resolve_recipient_email(recipient_email)
    recs_df = get_latest_recommendations_df(db_path=db_path)
    top5_df = get_top5_stocks_to_buy_df(db_path=db_path)
    kpis = compute_aggregate_trials_kpis(db_path=db_path)

    if recs_df.empty or top5_df.empty:
        raise RuntimeError("No hay recomendaciones ML disponibles en SQLite para generar el correo.")

    w_code = str(top5_df.iloc[0]["target_week_code"])
    t_mon = str(top5_df.iloc[0]["target_monday"])
    t_fri = str(top5_df.iloc[0]["target_friday"])

    # Asunto limpio sin caracteres especiales conflictivos en Windows cmd (&, ", %, <, >)
    subject = f"Resumen Semanal IA ({w_code}): Las 5 Acciones para Comprar (EE. UU. y Europa EUR)"

    europe_all = recs_df[recs_df["market"] == "EUROPE"].sort_values("rank_order").head(6).copy() if "market" in recs_df.columns else pd.DataFrame()
    total_alloc_eur = float(top5_df["suggested_allocation_eur"].sum()) if "suggested_allocation_eur" in top5_df.columns else 9200.0
    total_alloc_usd = float(top5_df["suggested_allocation_usd"].sum())

    # 1. Construcción de filas HTML de la tabla Top 5
    rows_html = []
    cards_html = []
    text_lines = [
        f"RESUMEN SEMANAL DE INVERSION IA - SEMANA {w_code} ({t_mon} a {t_fri})",
        "=" * 74,
        "LAS 5 ACCIONES QUE DEBERIAS COMPRAR (EE. UU. $ + MERCADOS EUROPEOS EUR):",
        "",
    ]

    for idx, (_, r) in enumerate(top5_df.iterrows(), 1):
        bg = "#FFFFFF" if idx % 2 == 1 else "#F8FAFC"
        mkt = str(r.get("market", "US"))
        curr = str(r.get("currency", "USD"))
        alpaca_ok = bool(r.get("alpaca_tradable", 1))
        px_native = float(r["last_close_price"])
        px_eur = float(r.get("last_close_eur") or px_native)
        alloc_eur = float(r.get("suggested_allocation_eur") or 0.0)
        alloc_usd = float(r.get("suggested_allocation_usd") or 0.0)

        if curr == "EUR":
            px_str = f"<strong>{px_eur:,.2f} &euro;</strong>"
            px_txt = f"{px_eur:,.2f} EUR"
        else:
            px_str = f"<strong>{px_eur:,.2f} &euro;</strong> <span style='color:#64748B;font-size:11px;'>(${px_native:,.2f})</span>"
            px_txt = f"{px_eur:,.2f} EUR (${px_native:,.2f})"

        venue_badge = (
            "<span style='background:#DBEAFE;color:#1E40AF;padding:2px 7px;border-radius:10px;font-size:11px;font-weight:600;'>EE. UU. &bull; Alpaca Paper</span>"
            if alpaca_ok
            else f"<span style='background:#FEF3C7;color:#92400E;padding:2px 7px;border-radius:10px;font-size:11px;font-weight:600;'>Europa (&euro;) &bull; {html.escape(str(r.get('country', 'UE')))}</span>"
        )

        ret_5d = float(r["predicted_return_5d_pct"])
        win_p = float(r["predicted_win_prob"]) * 100.0
        score = float(r["composite_ml_score"])
        tp = float(r.get("suggested_take_profit_pct") or 3.0)
        sl = float(r.get("suggested_stop_loss_pct") or -3.0)

        rows_html.append(
            f"<tr style='background:{bg};'>"
            f"<td style='padding:10px 8px;border-bottom:1px solid #E2E8F0;text-align:center;font-weight:700;color:#0F172A;'>{idx}</td>"
            f"<td style='padding:10px 8px;border-bottom:1px solid #E2E8F0;'>"
            f"<div style='font-weight:700;color:#0F172A;font-size:14px;'>{html.escape(str(r['ticker']))}</div>"
            f"<div style='color:#475569;font-size:12px;'>{html.escape(str(r['asset_name']))} ({html.escape(str(r['sector']))})</div>"
            f"</td>"
            f"<td style='padding:10px 8px;border-bottom:1px solid #E2E8F0;text-align:center;'>{venue_badge}</td>"
            f"<td style='padding:10px 8px;border-bottom:1px solid #E2E8F0;text-align:right;'>{px_str}</td>"
            f"<td style='padding:10px 8px;border-bottom:1px solid #E2E8F0;text-align:center;font-weight:700;color:#0F766E;'>{score:.1f}/100</td>"
            f"<td style='padding:10px 8px;border-bottom:1px solid #E2E8F0;text-align:right;font-weight:700;color:#059669;'>{ret_5d:+.2f}% <span style='color:#64748B;font-weight:400;font-size:11px;'>({win_p:.0f}% win)</span></td>"
            f"<td style='padding:10px 8px;border-bottom:1px solid #E2E8F0;text-align:right;'>"
            f"<strong>{alloc_eur:,.2f} &euro;</strong><br><span style='color:#64748B;font-size:11px;'>(${alloc_usd:,.0f} &bull; {float(r['suggested_weight_pct']):.1f}%)</span>"
            f"</td>"
            f"<td style='padding:10px 8px;border-bottom:1px solid #E2E8F0;text-align:center;font-size:12px;'>"
            f"<span style='color:#059669;font-weight:600;'>+{tp:.1f}%</span> / <span style='color:#DC2626;font-weight:600;'>{sl:.1f}%</span>"
            f"</td>"
            f"</tr>"
        )

        cards_html.append(
            f"<div style='background:#F8FAFC;border-left:4px solid #0F766E;padding:12px 14px;margin-bottom:10px;border-radius:4px;'>"
            f"<div style='font-weight:700;color:#0F172A;font-size:14px;margin-bottom:4px;'>"
            f"#{idx} {html.escape(str(r['ticker']))} &mdash; {html.escape(str(r['asset_name']))} "
            f"<span style='color:#0F766E;'>({html.escape(str(r['recommendation_action']))})</span>"
            f"</div>"
            f"<div style='font-size:12.5px;color:#334155;margin-bottom:3px;'>"
            f"<strong>Aprendizaje de eventos pasados ({float(r['past_events_score']):.0f}/100):</strong> "
            f"{html.escape(str(r.get('past_learning_summary', '')))}"
            f"</div>"
            f"<div style='font-size:12.5px;color:#334155;'>"
            f"<strong>Expectativas futuras ({float(r['future_expectations_score']):.0f}/100):</strong> "
            f"{html.escape(str(r.get('future_expectation_summary', '')))}"
            f"</div>"
            f"</div>"
        )

        venue_txt = "Alpaca Paper (US)" if alpaca_ok else f"Mercado Europeo EUR ({r.get('country', 'Europa')}, fuera de Alpaca)"
        text_lines.extend(
            [
                f"{idx}. {r['ticker']} - {r['asset_name']} [{venue_txt}]",
                f"   Precio: {px_txt} | Score IA: {score:.1f}/100 | Retorno 5d esp.: {ret_5d:+.2f}% (Prob. {win_p:.0f}%)",
                f"   Inversion sugerida: {alloc_eur:,.2f} EUR (${alloc_usd:,.2f}) | Take-Profit: +{tp:.1f}% | Stop-Loss: {sl:.1f}%",
                f"   - Pasado: {r.get('past_learning_summary', '')}",
                f"   - Futuro: {r.get('future_expectation_summary', '')}",
                "",
            ]
        )

    # 2. Bloque específico de Mercados Europeos en Euros (€)
    eu_rows_html = []
    if not europe_all.empty:
        text_lines.append("PANORAMA DE MERCADOS EUROPEOS (MONEDA EUR - BOLSAS .MC, .DE, .PA, .AS, .MI):")
        for _, er in europe_all.iterrows():
            eu_rows_html.append(
                f"<tr>"
                f"<td style='padding:7px 8px;border-bottom:1px solid #E2E8F0;font-weight:700;'>{html.escape(str(er['ticker']))}</td>"
                f"<td style='padding:7px 8px;border-bottom:1px solid #E2E8F0;'>{html.escape(str(er['asset_name']))}</td>"
                f"<td style='padding:7px 8px;border-bottom:1px solid #E2E8F0;'>{html.escape(str(er.get('country', 'Europa')))} ({html.escape(str(er['asset_type']))})</td>"
                f"<td style='padding:7px 8px;border-bottom:1px solid #E2E8F0;text-align:right;font-weight:600;'>{float(er['last_close_eur']):,.2f} &euro;</td>"
                f"<td style='padding:7px 8px;border-bottom:1px solid #E2E8F0;text-align:center;font-weight:600;'>{float(er['composite_ml_score']):.1f}</td>"
                f"<td style='padding:7px 8px;border-bottom:1px solid #E2E8F0;text-align:right;color:#059669;font-weight:600;'>{float(er['predicted_return_5d_pct']):+.2f}%</td>"
                f"<td style='padding:7px 8px;border-bottom:1px solid #E2E8F0;text-align:center;'>{html.escape(str(er['recommendation_action']))}</td>"
                f"</tr>"
            )
            text_lines.append(
                f" * {er['ticker']} ({er['asset_name']} - {er.get('country', 'UE')}): "
                f"{float(er['last_close_eur']):,.2f} EUR | Score {float(er['composite_ml_score']):.1f} | "
                f"Esp. 5d {float(er['predicted_return_5d_pct']):+.2f}% [{er['recommendation_action']}]"
            )

    eu_section_html = ""
    if eu_rows_html:
        eu_section_html = (
            "<h3 style='color:#1E3A8A;font-size:16px;margin-top:26px;margin-bottom:8px;'>"
            "&#127466;&#127482; Radar de Mercados Europeos en Euros (&euro;) (Incorporados al Modelo ML)"
            "</h3>"
            "<p style='font-size:12.5px;color:#475569;margin-top:0;margin-bottom:10px;'>"
            "Aunque Alpaca Paper opera únicamente valores listados en EE. UU., el motor de Machine Learning "
            "entrena y evalúa en paralelo las principales plazas europeas (Madrid, Fráncfort, París, Ámsterdam y Milán) en <strong>euros (&euro;)</strong>:"
            "</p>"
            "<table style='width:100%;border-collapse:collapse;font-size:12.5px;border:1px solid #E2E8F0;'>"
            "<thead><tr style='background:#1E3A8A;color:#FFFFFF;'>"
            "<th style='padding:8px;text-align:left;'>Ticker</th>"
            "<th style='padding:8px;text-align:left;'>Empresa / ETF</th>"
            "<th style='padding:8px;text-align:left;'>País</th>"
            "<th style='padding:8px;text-align:right;'>Cotización (&euro;)</th>"
            "<th style='padding:8px;text-align:center;'>Score ML</th>"
            "<th style='padding:8px;text-align:right;'>Ret. 5d Esp.</th>"
            "<th style='padding:8px;text-align:center;'>Señal</th>"
            "</tr></thead><tbody>"
            + "".join(eu_rows_html)
            + "</tbody></table>"
        )

    html_body = f"""<!DOCTYPE html>
<html lang="es">
<head><meta charset="utf-8"></head>
<body style="font-family:'Segoe UI',Arial,sans-serif;color:#1E293B;line-height:1.5;max-width:860px;margin:0 auto;padding:16px;">
  <div style="background:linear-gradient(135deg,#0F172A,#1E3A8A);color:#FFFFFF;padding:20px 24px;border-radius:8px;margin-bottom:18px;">
    <div style="font-size:12px;text-transform:uppercase;letter-spacing:1px;color:#93C5FD;">Alpaca ML Weekly Lab &bull; Asesor Cuantitativo Transatlántico</div>
    <h2 style="margin:6px 0 4px 0;font-size:21px;">Las 5 Acciones Recomendadas para Comprar &mdash; Semana {html.escape(w_code)}</h2>
    <div style="font-size:13px;color:#E2E8F0;">Ventana operativa: <strong>Lunes {html.escape(t_mon)} a Viernes {html.escape(t_fri)}</strong> (5 sesiones) &bull; Presupuesto referencia: <strong>{total_alloc_eur:,.2f} &euro;</strong> (${total_alloc_usd:,.0f} USD)</div>
  </div>

  <div style="background:#ECFDF5;border:1px solid #A7F3D0;padding:11px 15px;border-radius:6px;font-size:12.5px;color:#065F46;margin-bottom:18px;">
    <strong>Estado del Laboratorio ML ({kpis.get('completed_trials', 0)} semanas auditadas):</strong>
    P&amp;L Neto Auto-Venta ML: <strong>${kpis.get('cumulative_pnl_usd', 0.0):+,.2f}</strong> &bull;
    Alpha sobre mantener a viernes: <strong>${kpis.get('ml_exit_alpha_usd', 0.0):+,.2f}</strong> &bull;
    Precisión verificada en vigilancia post-venta: <strong>{kpis.get('exit_accuracy_pct', 0.0):.1f}% ventas acertadas</strong>.
  </div>

  <h3 style="color:#0F172A;font-size:16px;margin-bottom:8px;">&#127942; Top 5 Acciones Seleccionadas por IA (EE. UU. y Mercados Europeos en &euro;)</h3>
  <table style="width:100%;border-collapse:collapse;font-size:12.5px;border:1px solid #E2E8F0;margin-bottom:18px;">
    <thead>
      <tr style="background:#0F172A;color:#FFFFFF;">
        <th style="padding:9px 8px;text-align:center;">#</th>
        <th style="padding:9px 8px;text-align:left;">Acción / Sector</th>
        <th style="padding:9px 8px;text-align:center;">Mercado</th>
        <th style="padding:9px 8px;text-align:right;">Precio (&euro;)</th>
        <th style="padding:9px 8px;text-align:center;">Score IA</th>
        <th style="padding:9px 8px;text-align:right;">Expectativa 5d</th>
        <th style="padding:9px 8px;text-align:right;">Inversión (&euro; / $)</th>
        <th style="padding:9px 8px;text-align:center;">TP / SL</th>
      </tr>
    </thead>
    <tbody>
      {''.join(rows_html)}
    </tbody>
  </table>

  <h3 style="color:#0F172A;font-size:16px;margin-bottom:10px;">&#128269; Justificación por Acción (Eventos Pasados + Expectativas Futuras)</h3>
  {''.join(cards_html)}

  {eu_section_html}

  <div style="margin-top:24px;padding-top:12px;border-top:1px solid #E2E8F0;font-size:11.5px;color:#64748B;">
    Generado automáticamente el {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} por <strong>Alpaca ML Weekly Lab</strong>.
    Las órdenes automáticas en Alpaca operan exclusivamente con dinero simulado (Paper Trading). Los valores europeos en euros (&euro;) se integran desde Yahoo Finance para análisis y ejecución en intermediarios europeos.
  </div>
</body>
</html>"""

    return {
        "to": recipient,
        "subject": subject,
        "html_body": html_body,
        "text_body": "\n".join(text_lines),
        "top5_df": top5_df,
        "europe_df": europe_all,
        "week_code": w_code,
    }


def send_top5_stocks_email(
    db_path: Union[str, Path] = "data/portfolio.db",
    recipient_email: Optional[str] = None,
    save_html_path: Optional[Union[str, Path]] = "reports/email_top5_acciones.html",
    allow_gmail_cli: bool = True,
) -> EmailDeliveryResult:
    """
    Genera y envía el correo con las 5 acciones recomendadas para comprar:
    1) Guarda siempre una copia HTML lista para visualizar en `save_html_path`.
    2) Si hay credenciales SMTP en `.env` (`SMTP_USER` + `SMTP_APP_PASSWORD`), envía vía SMTP TLS.
    3) Si está disponible el CLI `gmail` autenticado, envía (o crea borrador en modo desatendido).
    """
    payload = build_top5_stocks_email_payload(db_path=db_path, recipient_email=recipient_email)
    recipient = payload["to"]
    subject = payload["subject"]
    html_body = payload["html_body"]
    text_body = payload["text_body"]

    saved_path_str = ""
    if save_html_path:
        p = Path(save_html_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(html_body, encoding="utf-8")
        saved_path_str = str(p.resolve())

    # Vía 0: Validación explícita de destinatario antes de intentar despacho
    if not recipient or "@" not in recipient:
        return EmailDeliveryResult(
            sent=False,
            is_draft=False,
            method="HTML_READY",
            recipient=recipient or "",
            subject=subject,
            html_path=saved_path_str,
            message=(
                f"Vista previa HTML guardada en '{saved_path_str}'. "
                "Indique una dirección de correo válida (por ejemplo, nombre@dominio.com) para enviarlo."
            ),
        )

    # Vía 1: SMTP configurado en .env
    try:
        from dotenv import find_dotenv, load_dotenv
        load_dotenv(find_dotenv())
    except Exception:
        pass

    smtp_user = os.getenv("SMTP_USER")
    smtp_pass = os.getenv("SMTP_APP_PASSWORD") or os.getenv("SMTP_PASSWORD")
    smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com")
    smtp_port = int(os.getenv("SMTP_PORT", "587"))

    if smtp_user and smtp_pass:
        try:
            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"] = smtp_user
            msg["To"] = recipient
            msg.attach(MIMEText(text_body, "plain", "utf-8"))
            msg.attach(MIMEText(html_body, "html", "utf-8"))

            with smtplib.SMTP(smtp_host, smtp_port, timeout=20) as server:
                server.starttls()
                server.login(smtp_user, smtp_pass)
                server.sendmail(smtp_user, [recipient], msg.as_string())

            return EmailDeliveryResult(
                sent=True,
                is_draft=False,
                method="SMTP",
                recipient=recipient,
                subject=subject,
                html_path=saved_path_str,
                message=f"Correo enviado con éxito a {recipient} mediante SMTP ({smtp_host}).",
            )
        except Exception as e:
            smtp_err = str(e)
        else:
            smtp_err = ""
    else:
        smtp_err = ""

    # Vía 2: CLI `gmail` de Google Workspace si está instalado y autenticado
    gmail_bin = shutil.which("gmail")
    if allow_gmail_cli and gmail_bin:
        tmp_fd, tmp_html = tempfile.mkstemp(suffix=".html", prefix="top5_email_")
        os.close(tmp_fd)
        try:
            Path(tmp_html).write_text(html_body, encoding="utf-8")
            unattended = bool(os.getenv("AGY_UNATTENDED"))
            subcmd = "create-draft" if unattended else "send"
            cmd = [
                gmail_bin,
                "mutate",
                subcmd,
                "--to",
                recipient,
                "--subject",
                subject,
                "--body-file",
                tmp_html,
                "--html",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if proc.returncode == 0:
                return EmailDeliveryResult(
                    sent=not unattended,
                    is_draft=unattended,
                    method="GMAIL_CLI",
                    recipient=recipient,
                    subject=subject,
                    html_path=saved_path_str,
                    message=(
                        f"Borrador creado en Gmail para {recipient}."
                        if unattended
                        else f"Correo enviado con éxito a {recipient} mediante Gmail."
                    ),
                )
            cli_out = (proc.stdout + "\n" + proc.stderr).strip()
        except Exception as e:
            cli_out = str(e)
        finally:
            try:
                os.remove(tmp_html)
            except Exception:
                pass
    else:
        cli_out = "CLI gmail no encontrado en PATH."

    reason_parts = []
    if smtp_err:
        reason_parts.append(f"SMTP: {smtp_err}")
    else:
        reason_parts.append("SMTP no configurado en .env (opcional: SMTP_USER y SMTP_APP_PASSWORD)")
    if cli_out:
        reason_parts.append(f"Gmail OAuth: {cli_out[:200]}")

    return EmailDeliveryResult(
        sent=False,
        is_draft=False,
        method="HTML_READY",
        recipient=recipient,
        subject=subject,
        html_path=saved_path_str,
        message=f"Resumen HTML preparado en '{saved_path_str}'. Pendiente de autenticación para envío: {' | '.join(reason_parts)}",
    )
