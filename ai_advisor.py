"""AI executive report generator (Gemini / OpenAI optional) and HTML report exporter."""

from __future__ import annotations

from datetime import date
from typing import List

import pandas as pd
import requests

from analytics import DiagnosticItem, PortfolioMetrics


def build_financial_prompt(
    holdings_df: pd.DataFrame,
    metrics: PortfolioMetrics,
    diagnostics: List[DiagnosticItem],
    investor_profile: str,
) -> str:
    """Build a structured financial analyst prompt for LLMs."""
    top_positions = holdings_df[["ticker", "categoria", "peso_pct", "ganancia_pct"]].to_string(index=False)
    diag_text = "\n".join(f"- [{d.level.upper()}] {d.title}: {d.detail}" for d in diagnostics)

    return f"""Actúa como un Analista Financiero Quant y Asesor de Datos en Mercado de Capitales (estilo institucional, claro y directo en español).
Analiza la siguiente cartera real de un inversor con perfil declarado: **{investor_profile}**.

### Métricas Clave de la Cartera
- Capital invertido: USD {metrics.total_invested:,.2f}
- Valor actual: USD {metrics.current_value:,.2f}
- Ganancia / Pérdida acumulada: USD {metrics.total_pnl:,.2f} ({metrics.total_pnl_pct:+.2f}%)
- Retorno del período analizado: {metrics.period_return_pct:+.2f}% vs. Benchmark (S&P 500): {metrics.benchmark_return_pct:+.2f}%
- Retorno anualizado (CAGR): {metrics.cagr_pct:+.2f}%
- Volatilidad anualizada: {metrics.volatility_pct:.2f}%
- Ratio de Sharpe: {metrics.sharpe_ratio:.2f} | Ratio de Sortino: {metrics.sortino_ratio:.2f}
- Máximo Drawdown: {metrics.max_drawdown_pct:.2f}% (fecha: {metrics.max_drawdown_date})
- Beta vs. S&P 500: {metrics.beta:.2f} | Alpha anualizado: {metrics.alpha_pct:+.2f}%
- Correlación promedio entre activos: {metrics.avg_correlation:.2f}
- VaR diario (95%): {metrics.var_95_daily_pct:.2f}%

### Posiciones Actuales
{top_positions}

### Alertas Automáticas Detectadas
{diag_text}

### Entrega solicitada (en español, formato Markdown limpio, máximo 450 palabras):
1. **Veredicto Ejecutivo (3 líneas):** diagnóstico directo de la salud actual de la cartera frente al perfil **{investor_profile}**.
2. **Fortalezas principales (2-3 puntos).**
3. **Riesgos ocultos o debilidades (2-3 puntos concretos con números).**
4. **Plan de acción sugerido en 3 pasos** (rebalanceo, diversificación o gestión de riesgo, sin recomendar compras ilegales ni prometer retornos).
5. Cierra con un breve aviso legal aclarando que es un análisis informativo y no asesoramiento financiero regulado.
"""


def generate_ai_report(
    provider: str,
    api_key: str,
    holdings_df: pd.DataFrame,
    metrics: PortfolioMetrics,
    diagnostics: List[DiagnosticItem],
    investor_profile: str,
) -> str:
    """Call Gemini or OpenAI REST API to produce a tailored executive report."""
    prompt = build_financial_prompt(holdings_df, metrics, diagnostics, investor_profile)

    if provider == "Gemini (Google AI Studio)":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key.strip()}"
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        resp = requests.post(url, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]

    if provider == "OpenAI (GPT-4o mini)":
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {api_key.strip()}", "Content-Type": "application/json"}
        payload = {
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": "Eres un analista financiero cuantitativo experto en gestión de carteras."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.4,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    raise ValueError("Proveedor de IA no soportado.")


def build_html_report(
    holdings_df: pd.DataFrame,
    metrics: PortfolioMetrics,
    diagnostics: List[DiagnosticItem],
    ai_summary: str = "",
) -> str:
    """Create a clean, branded HTML report ready to download or print to PDF."""
    rows_html = ""
    for _, r in holdings_df.iterrows():
        color = "#10B981" if r["ganancia_usd"] >= 0 else "#EF4444"
        rows_html += f"""
        <tr>
            <td><strong>{r['ticker']}</strong></td>
            <td>{r['nombre']}</td>
            <td>{r['categoria']}</td>
            <td style="text-align:right">{r['cantidad']:,.2f}</td>
            <td style="text-align:right">${r['precio_actual']:,.2f}</td>
            <td style="text-align:right">${r['valor_actual']:,.2f}</td>
            <td style="text-align:right;color:{color}">{r['ganancia_pct']:+.2f}%</td>
            <td style="text-align:right">{r['peso_pct']:.1f}%</td>
        </tr>
        """

    diag_html = "".join(
        f"<li><strong>{d.title}</strong>: {d.detail} <em>Recomendación: {d.recommendation}</em></li>"
        for d in diagnostics
    )
    ai_block = (
        f"<h2>Informe Ejecutivo IA</h2><div class='box'>{ai_summary.replace(chr(10), '<br>')}</div>"
        if ai_summary
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8" />
<title>Pulse Capital — Reporte de Cartera ({date.today().isoformat()})</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; background:#0B1120; color:#F1F5F9; padding:32px; max-width:960px; margin:auto; }}
  h1, h2 {{ color:#00D4AA; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:20px 0; }}
  .kpi {{ background:#111827; border:1px solid #1F2937; border-radius:10px; padding:14px; }}
  .kpi span {{ font-size:12px; color:#94A3B8; display:block; }}
  .kpi strong {{ font-size:20px; }}
  table {{ width:100%; border-collapse:collapse; margin-top:16px; background:#111827; border-radius:8px; overflow:hidden; }}
  th, td {{ padding:10px 12px; border-bottom:1px solid #1F2937; font-size:13px; }}
  th {{ background:#1E293B; text-align:left; color:#94A3B8; }}
  .box {{ background:#111827; border:1px solid #1F2937; border-radius:10px; padding:16px; line-height:1.6; }}
  .footer {{ margin-top:32px; font-size:12px; color:#94A3B8; border-top:1px solid #1F2937; padding-top:14px; }}
</style>
</head>
<body>
  <h1>Pulse Capital · Reporte de Cartera</h1>
  <p>Generado el {date.today().strftime('%d/%m/%Y')} · Por <strong>Cristian Enzo Palacios</strong> (Data & Finance Analytics)</p>
  <div class="kpis">
    <div class="kpi"><span>Valor Actual</span><strong>USD {metrics.current_value:,.2f}</strong></div>
    <div class="kpi"><span>Resultado Total</span><strong>{metrics.total_pnl_pct:+.2f}%</strong></div>
    <div class="kpi"><span>Ratio de Sharpe</span><strong>{metrics.sharpe_ratio:.2f}</strong></div>
    <div class="kpi"><span>Max Drawdown</span><strong>{metrics.max_drawdown_pct:.2f}%</strong></div>
  </div>
  <h2>Posiciones</h2>
  <table>
    <thead><tr><th>Ticker</th><th>Activo</th><th>Categoría</th><th style="text-align:right">Cant.</th><th style="text-align:right">Precio</th><th style="text-align:right">Valor</th><th style="text-align:right">G/P %</th><th style="text-align:right">Peso</th></tr></thead>
    <tbody>{rows_html}</tbody>
  </table>
  <h2>Diagnóstico Automático</h2>
  <div class="box"><ul>{diag_html}</ul></div>
  {ai_block}
  <div class="footer">
    Aviso: Este reporte tiene fines exclusivamente informativos y analíticos. No constituye asesoramiento financiero ni recomendación de compra/venta.<br>
    Contacto profesional: https://www.linkedin.com/in/cristian-enzo-palacios-40086278/
  </div>
</body>
</html>
"""
