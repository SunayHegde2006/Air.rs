use crate::tui::app::App;
use crate::tui::drafters::{HF_DRAFTERS, STRATEGIES};
use crate::tui::theme::Theme;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Cell, Paragraph, Row, Table, Wrap};
use ratatui::Frame;

pub fn render(f: &mut Frame<'_>, area: Rect, app: &App, theme: &Theme) {
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
        .split(area);

    // Left: Active speculative strategies
    let active_focus = app.drafters_focus == 0;
    let header = Row::new(["Strategy", "Kind", "Weights", "Status"]).style(theme.ember());
    let rows: Vec<Row<'_>> = STRATEGIES
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let is_active = app.speculative.eq_ignore_ascii_case(s.id);
            let is_sel = active_focus && i == app.drafters_strat_idx;
            let attached = app.drafter_checkpoints.get(s.id);
            let weights_lbl = if !s.needs_weights {
                "none needed"
            } else if attached.is_some() {
                "loaded"
            } else {
                "optional ckpt"
            };
            let status = if is_active { "★ ACTIVE" } else { "ready" };
            let st = if is_sel {
                theme.row_selected()
            } else if is_active {
                theme.ok()
            } else {
                theme.base()
            };
            Row::new(vec![
                Cell::from(s.name),
                Cell::from(s.kind),
                Cell::from(weights_lbl),
                Cell::from(status),
            ])
            .style(st)
        })
        .collect();

    let widths = [
        Constraint::Percentage(26),
        Constraint::Percentage(19),
        Constraint::Percentage(29),
        Constraint::Percentage(26),
    ];
    let left_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(10), Constraint::Length(6)])
        .split(cols[0]);

    f.render_widget(
        Table::new(rows, widths).header(header).block(
            Block::default()
                .title(Span::styled(
                    " Native Drafters (9) · [Enter] Swap · [l] Load ckpt · [x] Clear ",
                    if active_focus {
                        theme.accent()
                    } else {
                        theme.dim()
                    },
                ))
                .borders(Borders::ALL)
                .border_style(theme.border_style(active_focus))
                .style(theme.base()),
        ),
        left_chunks[0],
    );

    let sel = &STRATEGIES[app.drafters_strat_idx.min(STRATEGIES.len() - 1)];
    let ckpt_line = app
        .drafter_checkpoints
        .get(sel.id)
        .map(|p| p.as_str())
        .unwrap_or("(default / none attached)");
    let info = vec![
        Line::from(vec![
            Span::styled("Selected: ", theme.ember()),
            Span::raw(format!("{} ({})", sel.name, sel.id)),
        ]),
        Line::from(sel.notes),
        Line::from(vec![
            Span::styled("Checkpoint: ", theme.ember()),
            Span::raw(ckpt_line),
        ]),
    ];
    f.render_widget(
        Paragraph::new(info)
            .block(
                Block::default()
                    .title(Span::styled(" Details ", theme.ember()))
                    .borders(Borders::ALL)
                    .border_style(theme.border_style(false))
                    .style(theme.surface()),
            )
            .wrap(Wrap { trim: false }),
        left_chunks[1],
    );

    // Right: Downloadable HF drafter checkpoints
    let hf_focus = app.drafters_focus == 1;
    let hf_header = Row::new(["Drafter", "Algo", "Target"]).style(theme.ember());
    let hf_rows: Vec<Row<'_>> = HF_DRAFTERS
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let st = if hf_focus && i == app.drafters_hf_idx {
                theme.row_selected()
            } else {
                theme.base()
            };
            Row::new(vec![
                Cell::from(d.label),
                Cell::from(d.strategy_id),
                Cell::from(d.target_family),
            ])
            .style(st)
        })
        .collect();
    let hf_widths = [
        Constraint::Percentage(52),
        Constraint::Percentage(18),
        Constraint::Percentage(30),
    ];
    let right_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(10), Constraint::Length(6)])
        .split(cols[1]);

    f.render_widget(
        Table::new(hf_rows, hf_widths).header(hf_header).block(
            Block::default()
                .title(Span::styled(
                    " HuggingFace Drafters · [Tab] Focus · [Enter] Pull & Attach ",
                    if hf_focus {
                        theme.accent()
                    } else {
                        theme.dim()
                    },
                ))
                .borders(Borders::ALL)
                .border_style(theme.border_style(hf_focus))
                .style(theme.base()),
        ),
        right_chunks[0],
    );

    let sel_hf = &HF_DRAFTERS[app.drafters_hf_idx.min(HF_DRAFTERS.len() - 1)];
    let pull_status = if let Some((ref label, done, total)) = app.download_progress {
        match total {
            Some(t) if t > 0 => format!(
                "Downloading {label}: {}/{} MiB",
                done / 1_048_576,
                t / 1_048_576
            ),
            _ => format!("Downloading {label}: {} MiB", done / 1_048_576),
        }
    } else {
        format!("Repo: {}", sel_hf.repo_id)
    };
    f.render_widget(
        Paragraph::new(vec![
            Line::from(Span::styled(pull_status, theme.ok())),
            Line::from("Downloads into ~/.air-rs/hub/ and auto-attaches to the selected strategy."),
            Line::from("Tip: Press [7] Tune to benchmark active drafters on your GPU/CPU."),
        ])
        .block(
            Block::default()
                .title(Span::styled(" Status ", theme.ember()))
                .borders(Borders::ALL)
                .border_style(theme.border_style(false))
                .style(theme.surface()),
        )
        .wrap(Wrap { trim: false }),
        right_chunks[1],
    );
}
