use crate::tui::app::App;
use crate::tui::discovery::{format_bytes, VramFit};
use crate::tui::theme::Theme;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Cell, Gauge, Paragraph, Row, Table, Wrap};
use ratatui::Frame;

pub fn render(f: &mut Frame<'_>, area: Rect, app: &App, theme: &Theme) {
    let rows = if app.pull_progress.is_some() {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Min(6), Constraint::Length(3)])
            .split(area)
    } else {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Min(6), Constraint::Length(0)])
            .split(area)
    };

    let cols = if rows[0].width >= 96 {
        Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(62), Constraint::Percentage(38)])
            .split(rows[0])
    } else {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Percentage(60), Constraint::Percentage(40)])
            .split(rows[0])
    };

    render_table(f, cols[0], app, theme);
    render_inspector(f, cols[1], app, theme);

    if let Some((spec, done, total)) = &app.pull_progress {
        let ratio = total
            .filter(|&t| t > 0)
            .map(|t| (*done as f64 / t as f64).clamp(0.0, 1.0))
            .unwrap_or(0.0);
        let label = match total {
            Some(t) => format!("{} / {}", format_bytes(*done), format_bytes(*t)),
            None => format_bytes(*done),
        };
        f.render_widget(
            Gauge::default()
                .block(
                    Block::default()
                        .title(Span::styled(
                            format!(" Pulling {spec} (Ctrl+S cancel) "),
                            theme.ember(),
                        ))
                        .borders(Borders::ALL)
                        .border_style(theme.border_style(true))
                        .style(theme.surface()),
                )
                .gauge_style(theme.accent())
                .ratio(ratio)
                .label(label),
            rows[1],
        );
    }
}

fn render_table(f: &mut Frame<'_>, area: Rect, app: &App, theme: &Theme) {
    let header = Row::new(["Name", "Arch", "Format", "Size", "Fit", "Tok"])
        .style(theme.ember())
        .bottom_margin(0);
    let data_rows: Vec<Row<'_>> = app
        .models
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let fit_style = match m.fit {
                VramFit::Fits => theme.ok(),
                VramFit::Tight => theme.warn(),
                VramFit::Offload => theme.err(),
            };
            let st = if i == app.selected_model_idx {
                theme.row_selected()
            } else {
                theme.base()
            };
            let name_cell = if m.is_fixture {
                Cell::from(Span::styled(format!("{} [fix]", m.name), theme.dim()))
            } else {
                Cell::from(m.name.clone())
            };
            Row::new(vec![
                name_cell,
                Cell::from(m.arch.clone()),
                Cell::from(format!("{} {:.1}b", m.format_label, m.bpw)),
                Cell::from(format_bytes(m.size_bytes)),
                Cell::from(Span::styled(m.fit.badge(), fit_style)),
                Cell::from(if m.has_tokenizer { "✓" } else { "–" }),
            ])
            .style(st)
        })
        .collect();

    let widths = [
        Constraint::Percentage(30),
        Constraint::Percentage(18),
        Constraint::Percentage(18),
        Constraint::Percentage(12),
        Constraint::Percentage(15),
        Constraint::Percentage(7),
    ];
    let n_real = app.models.iter().filter(|m| !m.is_fixture).count();
    let n_fix = app.models.len() - n_real;
    let title = if n_fix > 0 {
        format!(" Models ({n_real} real, {n_fix} test fixtures) ")
    } else {
        format!(" Discovered Models ({n_real}) ")
    };
    let table = Table::new(data_rows, widths).header(header).block(
        Block::default()
            .title(Span::styled(title, theme.accent()))
            .borders(Borders::ALL)
            .border_style(theme.border_style(true))
            .style(theme.base()),
    );
    f.render_widget(table, area);
}

fn render_inspector(f: &mut Frame<'_>, area: Rect, app: &App, theme: &Theme) {
    let block = Block::default()
        .title(Span::styled(" Inspector & Actions ", theme.ember()))
        .borders(Borders::ALL)
        .border_style(theme.border_style(false))
        .style(theme.surface());

    let lines = if let Some(m) = app.models.get(app.selected_model_idx) {
        vec![
            Line::from(vec![
                Span::styled("Name:      ", theme.dim()),
                Span::styled(m.name.clone(), theme.accent()),
            ]),
            Line::from(format!("Arch:      {}", m.arch)),
            Line::from(format!("Format:    {} ({:.3} bpw)", m.format_label, m.bpw)),
            Line::from(format!("Size:      {}", format_bytes(m.size_bytes))),
            Line::from(format!("Tensors:   {}", m.tensor_count)),
            Line::from(format!(
                "Context:   {}",
                m.context_length
                    .map(|c| c.to_string())
                    .unwrap_or_else(|| "unknown".into())
            )),
            Line::from(format!(
                "Tokenizer: {}",
                if m.has_tokenizer { "yes" } else { "missing" }
            )),
            Line::from(format!(
                "MTP / Had: {} / {}",
                if m.has_mtp { "yes" } else { "no" },
                if m.hadamard { "yes" } else { "no" }
            )),
            Line::from(Span::styled(m.path.display().to_string(), theme.dim())),
            if m.is_fixture {
                Line::from(Span::styled(
                    "Note: 64-dim test fixture, not a real LLM. [p] Pull GGUF/HF model.",
                    theme.warn(),
                ))
            } else {
                Line::from("")
            },
            Line::from(Span::styled("[Enter] Load to Chat", theme.accent())),
            Line::from("[q] Send to Quantize Studio"),
            Line::from("[s] Serve via OpenAI API"),
            Line::from("[e] Evaluate Perplexity"),
            Line::from("[p] Pull from HuggingFace  [+] Add Dir"),
            Line::from("[d] Delete from disk  [r] Rescan"),
        ]
    } else {
        vec![
            Line::from("No local models found."),
            Line::from(""),
            Line::from("Scanned: ~/.air-rs/hub, ./models, ./tests/fixtures"),
            Line::from("Press [p] to pull from HuggingFace or [+] to add a directory."),
        ]
    };

    f.render_widget(
        Paragraph::new(lines)
            .block(block)
            .wrap(Wrap { trim: false }),
        area,
    );
}
