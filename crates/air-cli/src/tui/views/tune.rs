use crate::tui::app::App;
use crate::tui::theme::Theme;
use crate::tui::tune::TUNE_CANDIDATES;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Cell, Gauge, Paragraph, Row, Table, Wrap};
use ratatui::Frame;

pub fn render(f: &mut Frame<'_>, area: Rect, app: &App, theme: &Theme) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(5),
            Constraint::Length(4),
            Constraint::Min(8),
        ])
        .split(area);

    let model_lbl = app
        .loaded_model_path
        .as_deref()
        .unwrap_or("in-memory-256 (load a model in [2] to tune real weights)");
    let checklist = vec![
        Line::from(vec![
            Span::styled("  ok  Engine    ", theme.ok()),
            Span::raw(format!(
                "Air.rs v{} ({})",
                env!("CARGO_PKG_VERSION"),
                app.backend
            )),
        ]),
        Line::from(vec![
            Span::styled("  ok  Model     ", theme.ok()),
            Span::raw(model_lbl),
        ]),
        Line::from(vec![
            Span::styled(
                if app.tune_running {
                    "  >   Tuning    "
                } else if app.tune_report.is_some() {
                    "  ok  Tuned     "
                } else {
                    "  ·   Tuning    "
                },
                if app.tune_running {
                    theme.accent()
                } else if app.tune_report.is_some() {
                    theme.ok()
                } else {
                    theme.dim()
                },
            ),
            Span::raw(if app.tune_running {
                "Measuring real speculative + gamma candidates..."
            } else if let Some(ref r) = app.tune_report {
                r.winner.label.as_str()
            } else {
                "Press [Enter] to sweep 6 real engine configurations"
            }),
        ]),
    ];
    f.render_widget(
        Paragraph::new(checklist).block(
            Block::default()
                .title(Span::styled(" Air.rs Launch · Tuning ", theme.accent()))
                .borders(Borders::ALL)
                .border_style(theme.border_style(true))
                .style(theme.surface()),
        ),
        rows[0],
    );

    let (ratio, label) = if let Some((idx, total, ref lbl, eta)) = app.tune_progress {
        let r = if total > 0 {
            (idx as f64 / total as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let eta_s = eta.map(|s| format!(" · ~{s:.0}s left")).unwrap_or_default();
        (r, format!("Measurement {idx} of {total}{eta_s} · {lbl}"))
    } else if app.tune_report.is_some() {
        (
            1.0,
            "Complete — winner saved to ~/.air-rs/tuning.json".to_string(),
        )
    } else {
        (
            0.0,
            "Idle — stopping anytime leaves saved settings untouched".to_string(),
        )
    };
    f.render_widget(
        Gauge::default()
            .block(
                Block::default()
                    .title(Span::styled(
                        " Progress (s stop safely · nothing changes until done) ",
                        theme.ember(),
                    ))
                    .borders(Borders::ALL)
                    .border_style(theme.border_style(app.tune_running))
                    .style(theme.surface()),
            )
            .gauge_style(theme.accent())
            .ratio(ratio)
            .label(label),
        rows[1],
    );

    // Results table
    if let Some(ref rep) = app.tune_report {
        let header =
            Row::new(["Candidate", "Spec", "Gamma", "Tok/s", "Δ vs Base"]).style(theme.ember());
        let data_rows: Vec<Row<'_>> = rep
            .measurements
            .iter()
            .map(|m| {
                let is_win = m.label == rep.winner.label;
                let st = if is_win { theme.ok() } else { theme.base() };
                Row::new(vec![
                    Cell::from(if is_win {
                        format!("★ {}", m.label)
                    } else {
                        m.label.clone()
                    }),
                    Cell::from(m.speculative.clone()),
                    Cell::from(m.gamma.to_string()),
                    Cell::from(format!("{:.1}", m.tok_per_sec)),
                    Cell::from(format!("{:+.1}%", m.delta_vs_baseline_pct)),
                ])
                .style(st)
            })
            .collect();
        let widths = [
            Constraint::Percentage(40),
            Constraint::Percentage(15),
            Constraint::Percentage(11),
            Constraint::Percentage(16),
            Constraint::Percentage(18),
        ];
        f.render_widget(
            Table::new(data_rows, widths).header(header).block(
                Block::default()
                    .title(Span::styled(
                        format!(" Results (saved: {}) · [a] Apply Winner ", rep.saved_path),
                        theme.ok(),
                    ))
                    .borders(Borders::ALL)
                    .border_style(theme.border_style(false))
                    .style(theme.base()),
            ),
            rows[2],
        );
    } else {
        let mut lines = vec![
            Line::from(Span::styled(
                "Close other heavy programs while measuring. Stop anytime with [s].",
                theme.dim(),
            )),
            Line::from(""),
        ];
        for c in TUNE_CANDIDATES {
            lines.push(Line::from(format!(
                "  · {:<28} spec={:<8} γ={}",
                c.label, c.speculative, c.gamma
            )));
        }
        f.render_widget(
            Paragraph::new(lines)
                .block(
                    Block::default()
                        .title(Span::styled(
                            " Tuning Plan (6 measurements) ",
                            theme.ember(),
                        ))
                        .borders(Borders::ALL)
                        .border_style(theme.border_style(false))
                        .style(theme.base()),
                )
                .wrap(Wrap { trim: false }),
            rows[2],
        );
    }
}
