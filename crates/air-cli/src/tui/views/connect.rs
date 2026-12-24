use crate::tui::app::App;
use crate::tui::connect::{render_harness_config, HARNESSES};
use crate::tui::theme::Theme;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Cell, Paragraph, Row, Table, Wrap};
use ratatui::Frame;

pub fn render(f: &mut Frame<'_>, area: Rect, app: &App, theme: &Theme) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Percentage(46),
            Constraint::Min(8),
        ])
        .split(area);

    let host = if app.server.host == "0.0.0.0" {
        "127.0.0.1"
    } else {
        app.server.host.as_str()
    };
    let model_id = if app.loaded_model_name == "(none)" {
        "air-model"
    } else {
        app.loaded_model_name.as_str()
    };
    let key_state = if app.server.api_key.trim().is_empty() {
        "off"
    } else if app.connect_show_key {
        "shown"
    } else {
        "masked"
    };

    let banner = vec![
        Line::from(vec![
            Span::styled("URL ", theme.dim()),
            Span::styled(format!("http://{host}:{}/v1", app.server.port), theme.accent()),
            Span::styled("   model ", theme.dim()),
            Span::styled(model_id, theme.ember()),
            Span::styled(format!("   key {key_state} (k show)"), theme.dim()),
        ]),
        Line::from(Span::styled(
            "Claude Code & Anthropic apps omit /v1 · Live endpoints: /v1/chat/completions, /v1/responses, /v1/messages",
            theme.dim(),
        )),
    ];
    f.render_widget(
        Paragraph::new(banner).block(
            Block::default()
                .title(Span::styled(" Connect an App ", theme.accent()))
                .borders(Borders::ALL)
                .border_style(theme.border_style(false))
                .style(theme.surface()),
        ),
        rows[0],
    );

    // Harness table
    let header = Row::new(["App", "Works with", "Config Path", "This server"]).style(theme.ember());
    let data_rows: Vec<Row<'_>> = HARNESSES
        .iter()
        .enumerate()
        .map(|(i, h)| {
            let status = app
                .connect_status
                .get(h.id)
                .map(String::as_str)
                .unwrap_or("Not checked");
            let st_style = if status.starts_with('✓') {
                theme.ok()
            } else if status.starts_with('✗') || status.starts_with("offline") {
                theme.err()
            } else {
                theme.dim()
            };
            let row_style = if i == app.connect_idx {
                theme.row_selected()
            } else {
                theme.base()
            };
            Row::new(vec![
                Cell::from(h.name),
                Cell::from(h.works_with),
                Cell::from(Span::styled(h.config_path, theme.dim())),
                Cell::from(Span::styled(status.to_string(), st_style)),
            ])
            .style(row_style)
        })
        .collect();
    let widths = [
        Constraint::Percentage(22),
        Constraint::Percentage(20),
        Constraint::Percentage(36),
        Constraint::Percentage(22),
    ];
    f.render_widget(
        Table::new(data_rows, widths).header(header).block(
            Block::default()
                .title(Span::styled(
                    format!(" Harnesses ({}) — ↑/↓ Select ", HARNESSES.len()),
                    theme.accent(),
                ))
                .borders(Borders::ALL)
                .border_style(theme.border_style(true))
                .style(theme.base()),
        ),
        rows[1],
    );

    // Selected config preview + Good to know
    let spec = &HARNESSES[app.connect_idx.min(HARNESSES.len() - 1)];
    let snippet = render_harness_config(
        spec,
        host,
        app.server.port,
        model_id,
        &app.server.api_key,
        app.connect_show_key,
    );
    let mut detail_lines: Vec<Line<'_>> = snippet
        .lines()
        .take(14)
        .map(|l| Line::from(Span::styled(l.to_string(), theme.base())))
        .collect();
    detail_lines.push(Line::from(""));
    detail_lines.push(Line::from(Span::styled("Good to know", theme.ember())));
    for note in spec.notes {
        detail_lines.push(Line::from(Span::styled(format!("  – {note}"), theme.dim())));
    }
    f.render_widget(
        Paragraph::new(detail_lines)
            .block(
                Block::default()
                    .title(Span::styled(
                        format!(" {} setup · {} ", spec.name, spec.config_path),
                        theme.ember(),
                    ))
                    .borders(Borders::ALL)
                    .border_style(theme.border_style(false))
                    .style(theme.surface()),
            )
            .wrap(Wrap { trim: false }),
        rows[2],
    );
}
