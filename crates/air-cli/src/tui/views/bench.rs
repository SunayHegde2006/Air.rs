use crate::tui::app::{App, BenchSubTab};
use crate::tui::discovery::format_bytes;
use crate::tui::theme::Theme;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Gauge, Paragraph, Sparkline, Wrap};
use ratatui::Frame;

pub fn render(f: &mut Frame<'_>, area: Rect, app: &App, theme: &Theme) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(5),
            Constraint::Length(1),
            Constraint::Min(6),
        ])
        .split(area);

    // Hardware header card
    let s = &app.system;
    let cc = s
        .compute_cap
        .map(|(a, b)| format!("CC {a}.{b}"))
        .unwrap_or_else(|| "Host SIMD".into());
    let hw_lines = vec![
        Line::from(vec![
            Span::styled(format!(" {} ", s.backend), theme.tab_active()),
            Span::styled(format!("  {}  ({cc})", s.device_name), theme.base()),
        ]),
        Line::from(vec![
            Span::styled("Memory: ", theme.dim()),
            Span::raw(format!("{}   ", format_bytes(s.total_mem_bytes))),
            Span::styled("Units: ", theme.dim()),
            Span::raw(format!("{}   ", s.compute_units)),
            Span::styled("Bus: ", theme.dim()),
            Span::raw(format!("{}-bit   ", s.bus_width_bits)),
            Span::styled("Peak BW: ", theme.dim()),
            Span::styled(format!("{:.1} GB/s", s.peak_bandwidth_gbps), theme.ember()),
        ]),
    ];
    f.render_widget(
        Paragraph::new(hw_lines).block(
            Block::default()
                .title(Span::styled(" System Hardware Profile ", theme.accent()))
                .borders(Borders::ALL)
                .border_style(theme.border_style(false))
                .style(theme.surface()),
        ),
        rows[0],
    );

    // Sub-tab bar
    let mut tabs = Vec::new();
    for t in [
        BenchSubTab::Bench,
        BenchSubTab::Perplexity,
        BenchSubTab::Embed,
    ] {
        let st = if app.bench_subtab == t {
            theme.tab_active()
        } else {
            theme.tab_inactive()
        };
        tabs.push(Span::styled(format!(" {} ", t.label()), st));
        tabs.push(Span::raw(" "));
    }
    f.render_widget(
        Paragraph::new(Line::from(tabs)).style(theme.chrome()),
        rows[1],
    );

    match app.bench_subtab {
        BenchSubTab::Bench => render_bench_tab(f, rows[2], app, theme),
        BenchSubTab::Perplexity => render_ppl_tab(f, rows[2], app, theme),
        BenchSubTab::Embed => render_embed_tab(f, rows[2], app, theme),
    }
}

fn render_bench_tab(f: &mut Frame<'_>, area: Rect, app: &App, theme: &Theme) {
    let mut lines = vec![
        Line::from(vec![
            Span::styled("Iterations: ", theme.dim()),
            Span::styled(format!("{} (+/-)", app.bench_iterations), theme.ember()),
            Span::raw("   [Enter] Run benchmark"),
        ]),
        Line::from(""),
    ];
    if let Some(cur) = &app.bench_last {
        lines.push(Line::from(Span::styled(
            format!("Backend:    {}", cur.backend_label),
            theme.base(),
        )));
        if let (Some(ms), Some(gbps)) = (cur.d2d_avg_ms, cur.d2d_gbps) {
            lines.push(Line::from(format!(
                "D2D 32MiB:  {ms:.3} ms avg | {gbps:.2} GB/s"
            )));
        }
        let delta = app.bench_prev.as_ref().map(|p| {
            let pct = ((cur.tok_per_sec - p.tok_per_sec) / p.tok_per_sec.max(1e-9)) * 100.0;
            format!("  (Δ {pct:+.1}% vs prev {:.1})", p.tok_per_sec)
        });
        lines.push(Line::from(vec![
            Span::styled("Throughput: ", theme.dim()),
            Span::styled(format!("{:.2} tok/s", cur.tok_per_sec), theme.ok()),
            Span::styled(delta.unwrap_or_default(), theme.ember()),
        ]));
        lines.push(Line::from(format!(
            "Tokens:     {} in {:.3}s",
            cur.tokens, cur.elapsed_secs
        )));
    } else {
        lines.push(Line::from(Span::styled(
            "No benchmark run yet. Press [Enter] to measure throughput.",
            theme.dim(),
        )));
    }
    f.render_widget(
        Paragraph::new(lines)
            .block(
                Block::default()
                    .title(Span::styled(" Throughput Benchmark ", theme.accent()))
                    .borders(Borders::ALL)
                    .border_style(theme.border_style(true))
                    .style(theme.base()),
            )
            .wrap(Wrap { trim: false }),
        area,
    );
}

fn render_ppl_tab(f: &mut Frame<'_>, area: Rect, app: &App, theme: &Theme) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(5),
            Constraint::Length(3),
            Constraint::Min(3),
        ])
        .split(area);

    let info = vec![
        Line::from(format!(
            "Model: {}   File: {}",
            app.loaded_model_name, app.ppl_file
        )),
        Line::from(format!(
            "Context: {}   Chunks: {}   [Enter] Evaluate",
            app.ppl_context, app.ppl_chunks
        )),
        Line::from(vec![
            Span::styled("Latest PPL: ", theme.dim()),
            Span::styled(
                app.ppl_last
                    .map(|p| format!("{p:.4}"))
                    .unwrap_or_else(|| "—".into()),
                theme.ok(),
            ),
        ]),
    ];
    f.render_widget(
        Paragraph::new(info).block(
            Block::default()
                .title(Span::styled(" Perplexity Evaluation (G3) ", theme.accent()))
                .borders(Borders::ALL)
                .border_style(theme.border_style(true))
                .style(theme.base()),
        ),
        chunks[0],
    );

    let (ratio, lbl) = match app.ppl_progress {
        Some((c, t)) if t > 0 => (
            (c as f64 / t as f64).clamp(0.0, 1.0),
            format!("chunk {c}/{t}"),
        ),
        _ => (0.0, "Idle".into()),
    };
    f.render_widget(
        Gauge::default()
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(theme.border_style(false)),
            )
            .gauge_style(theme.accent())
            .ratio(ratio)
            .label(lbl),
        chunks[1],
    );

    let data: Vec<u64> = if app.ppl_curve.is_empty() {
        vec![0]
    } else {
        app.ppl_curve.iter().copied().collect()
    };
    f.render_widget(
        Sparkline::default()
            .block(
                Block::default()
                    .title(Span::styled(" PPL Curve ", theme.ember()))
                    .borders(Borders::ALL)
                    .border_style(theme.border_style(false)),
            )
            .data(&data)
            .style(theme.ember()),
        chunks[2],
    );
}

fn render_embed_tab(f: &mut Frame<'_>, area: Rect, app: &App, theme: &Theme) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Length(3),
            Constraint::Min(3),
        ])
        .split(area);

    f.render_widget(
        Paragraph::new(app.embed_text_a.as_str()).block(
            Block::default()
                .title(Span::styled(" Text A (Tab to switch) ", theme.accent()))
                .borders(Borders::ALL)
                .border_style(theme.border_style(app.embed_focus == 0))
                .style(theme.surface()),
        ),
        chunks[0],
    );
    f.render_widget(
        Paragraph::new(app.embed_text_b.as_str()).block(
            Block::default()
                .title(Span::styled(" Text B ", theme.accent()))
                .borders(Borders::ALL)
                .border_style(theme.border_style(app.embed_focus == 1))
                .style(theme.surface()),
        ),
        chunks[1],
    );

    let mut res = vec![Line::from(format!(
        "Pooling: {} [Ctrl+L]   Normalize: {} [Ctrl+N]   [Enter] Compute Cosine",
        app.embed_pooling, app.embed_normalize
    ))];
    if let Some((dim, na, nb, cos)) = app.embed_last {
        res.push(Line::from(""));
        res.push(Line::from(vec![
            Span::styled("Dim: ", theme.dim()),
            Span::raw(format!("{dim}   ")),
            Span::styled("||A||: ", theme.dim()),
            Span::raw(format!("{na:.4}   ")),
            Span::styled("||B||: ", theme.dim()),
            Span::raw(format!("{nb:.4}   ")),
            Span::styled("Cosine: ", theme.dim()),
            Span::styled(format!("{cos:.4}"), theme.ok()),
        ]));
    }
    f.render_widget(
        Paragraph::new(res).block(
            Block::default()
                .title(Span::styled(" Embedding Playground ", theme.ember()))
                .borders(Borders::ALL)
                .border_style(theme.border_style(false))
                .style(theme.base()),
        ),
        chunks[2],
    );
}
