use crate::tui::app::App;
use crate::tui::discovery::{compute_vram_fit, estimate_quant_bytes, format_bytes};
use crate::tui::theme::Theme;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Gauge, List, ListItem, Paragraph, Wrap};
use ratatui::Frame;

pub fn render(f: &mut Frame<'_>, area: Rect, app: &App, theme: &Theme) {
    let cols = if area.width >= 96 {
        Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(48), Constraint::Percentage(52)])
            .split(area)
    } else {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
            .split(area)
    };

    let left = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(46), Constraint::Percentage(54)])
        .split(cols[0]);

    // Source picker
    let items: Vec<ListItem<'_>> = app
        .models
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let st = if i == app.quant_source_idx {
                theme.row_selected()
            } else {
                theme.base()
            };
            ListItem::new(format!(
                "{}  ({})  {}",
                m.name,
                m.format_label,
                format_bytes(m.size_bytes)
            ))
            .style(st)
        })
        .collect();
    f.render_widget(
        List::new(items).block(
            Block::default()
                .title(Span::styled(" Source Model (↑/↓) ", theme.accent()))
                .borders(Borders::ALL)
                .border_style(theme.border_style(true))
                .style(theme.base()),
        ),
        left[0],
    );

    // Format selector with family tabs (F1-F6) and scrollable viewport
    let active_fam = app.quant_format.family();
    let fam_spans: Vec<Span<'_>> = air_uqe::ALL_FAMILIES
        .iter()
        .enumerate()
        .flat_map(|(i, &fam)| {
            let st = if fam == active_fam {
                theme.accent()
            } else {
                theme.dim()
            };
            let sep = if i > 0 { " │ " } else { " " };
            vec![Span::raw(sep), Span::styled(air_uqe::family_label(fam), st)]
        })
        .collect();
    let fam_formats = air_uqe::formats_in_family(active_fam);
    let sel_in_fam = fam_formats
        .iter()
        .position(|s| s.name == app.quant_format.cli_name())
        .unwrap_or(0);
    let inner_h = left[1].height.saturating_sub(4).max(1) as usize;
    let scroll_start = sel_in_fam.saturating_sub(inner_h.saturating_sub(1));

    let mut fmt_lines = vec![Line::from(fam_spans)];
    for (i, spec) in fam_formats
        .iter()
        .enumerate()
        .skip(scroll_start)
        .take(inner_h)
    {
        let active = i == sel_in_fam;
        let mark = if active { "●" } else { "○" };
        let st = if active {
            theme.accent()
        } else {
            theme.muted()
        };
        fmt_lines.push(Line::from(vec![
            Span::styled(format!(" {mark} {:<16}", spec.name), st),
            Span::styled(format!("{:>6.3}b  ", spec.bpw), theme.ember()),
            Span::styled(spec.tagline, theme.dim()),
        ]));
    }
    let fmt_title = format!(
        " Target Format ({}/{} · [ ] Family · ←/→ Format) ",
        sel_in_fam + 1,
        fam_formats.len()
    );
    f.render_widget(
        Paragraph::new(fmt_lines).block(
            Block::default()
                .title(Span::styled(fmt_title, theme.ember()))
                .borders(Borders::ALL)
                .border_style(theme.border_style(false))
                .style(theme.surface()),
        ),
        left[1],
    );

    // Right pane: before/after projection + progress + post-run actions
    let right = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(8), Constraint::Length(4)])
        .split(cols[1]);

    let proj_lines = if let Some(src) = app.models.get(app.quant_source_idx) {
        let est_bytes = estimate_quant_bytes(src.size_bytes, src.bpw, app.quant_format.bpw());
        let ratio = if est_bytes > 0 {
            src.size_bytes as f64 / est_bytes as f64
        } else {
            1.0
        };
        let fit_after = compute_vram_fit(est_bytes, app.system.total_mem_bytes);
        let mut ls = vec![
            Line::from(vec![
                Span::styled("Source:       ", theme.dim()),
                Span::raw(format!("{} ({})", src.name, src.format_label)),
            ]),
            Line::from(format!(
                "Before:       {} @ {:.2} bpw",
                format_bytes(src.size_bytes),
                src.bpw
            )),
            Line::from(vec![
                Span::styled("Projected:    ", theme.dim()),
                Span::styled(
                    format!(
                        "{} @ {:.3} bpw  ({ratio:.2}× smaller)",
                        format_bytes(est_bytes),
                        app.quant_format.bpw()
                    ),
                    theme.ok(),
                ),
            ]),
            Line::from(format!(
                "Block Align:  {} weights/block",
                app.quant_format.block_size()
            )),
            Line::from(format!(
                "Fit Change:   {} → {}",
                src.fit.badge(),
                fit_after.badge()
            )),
            Line::from(format!("Output Path:  {}", app.quant_output)),
            Line::from(""),
            Line::from(Span::styled("[Enter] Start Quantization", theme.accent())),
        ];
        if let Some(summary) = &app.quant_last_summary {
            ls.push(Line::from(""));
            ls.push(Line::from(Span::styled(
                format!("Last run: {summary}"),
                theme.ok(),
            )));
            ls.push(Line::from("[c] Chat with output   [e] Eval Perplexity"));
        }
        ls
    } else {
        vec![Line::from(
            "No source models discovered. Press [2] Models first.",
        )]
    };

    f.render_widget(
        Paragraph::new(proj_lines)
            .block(
                Block::default()
                    .title(Span::styled(
                        " Quantize Studio — Before vs After ",
                        theme.accent(),
                    ))
                    .borders(Borders::ALL)
                    .border_style(theme.border_style(false))
                    .style(theme.surface()),
            )
            .wrap(Wrap { trim: false }),
        right[0],
    );

    let (ratio, label) = if let Some((tensor, idx, total)) = &app.quant_progress {
        let r = if *total > 0 {
            (*idx as f64 / *total as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (r, format!("{idx}/{total} · {tensor}"))
    } else {
        (0.0, "Idle".to_string())
    };
    f.render_widget(
        Gauge::default()
            .block(
                Block::default()
                    .title(Span::styled(" Progress ", theme.ember()))
                    .borders(Borders::ALL)
                    .border_style(theme.border_style(app.quant_progress.is_some()))
                    .style(theme.surface()),
            )
            .gauge_style(theme.accent())
            .ratio(ratio)
            .label(label),
        right[1],
    );
}
