use crate::tui::app::{App, SnippetTab};
use crate::tui::theme::Theme;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};
use ratatui::Frame;

pub fn render(f: &mut Frame<'_>, area: Rect, app: &App, theme: &Theme) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(9),
            Constraint::Length(7),
            Constraint::Min(5),
        ])
        .split(area);

    // Top config form
    let status_badge = if app.server.running {
        Span::styled(
            format!(" ● LIVE {} ", app.server.endpoint_url()),
            theme.ok(),
        )
    } else {
        Span::styled(" ○ STOPPED ", theme.err())
    };
    let key_display = if app.server.mask_key && !app.server.api_key.is_empty() {
        "•".repeat(app.server.api_key.chars().count().min(20))
    } else {
        app.server.api_key.clone()
    };
    let fields = [
        ("Host", app.server.host.as_str()),
        ("Port", &app.server.port.to_string()),
        ("Model", app.server.model_path.as_str()),
        ("TLS Cert", app.server.tls_cert.as_str()),
        ("TLS Key", app.server.tls_key.as_str()),
        ("API Keys", key_display.as_str()),
        ("Rate RPM", app.server.rate_limit_rpm.as_str()),
    ];
    let mut form_lines: Vec<Line<'_>> = Vec::new();
    for (i, (label, val)) in fields.iter().enumerate() {
        let active = i == app.server.active_field;
        let lbl_style = if active { theme.accent() } else { theme.dim() };
        let val_style = if active {
            theme.row_selected()
        } else {
            theme.surface()
        };
        form_lines.push(Line::from(vec![
            Span::styled(format!("{label:<10}"), lbl_style),
            Span::styled(
                if active {
                    format!(" {val}█ ")
                } else {
                    format!(" {val} ")
                },
                val_style,
            ),
        ]));
    }
    let form_block = Block::default()
        .title(Line::from(vec![
            Span::styled(" Server Control ", theme.accent()),
            status_badge,
            Span::styled(" [Enter/Ctrl+Space Toggle] ", theme.dim()),
        ]))
        .borders(Borders::ALL)
        .border_style(theme.border_style(true))
        .style(theme.surface());
    f.render_widget(Paragraph::new(form_lines).block(form_block), rows[0]);

    // Snippets
    let mut tab_spans = vec![Span::styled(
        " Client Snippet (Ctrl+T next · Ctrl+Y copy): ",
        theme.ember(),
    )];
    for t in [
        SnippetTab::Curl,
        SnippetTab::OpenAiPython,
        SnippetTab::LangChain,
        SnippetTab::LlamaIndex,
    ] {
        let st = if t == app.server.snippet_tab {
            theme.tab_active()
        } else {
            theme.tab_inactive()
        };
        tab_spans.push(Span::styled(format!(" {} ", t.label()), st));
        tab_spans.push(Span::raw(" "));
    }
    f.render_widget(
        Paragraph::new(app.server.active_snippet())
            .block(
                Block::default()
                    .title(Line::from(tab_spans))
                    .borders(Borders::ALL)
                    .border_style(theme.border_style(false))
                    .style(theme.base()),
            )
            .wrap(Wrap { trim: false }),
        rows[1],
    );

    // Request log tail
    let mut log_lines: Vec<Line<'_>> = Vec::new();
    for row in app
        .server
        .logs
        .iter()
        .take(rows[2].height.saturating_sub(2) as usize)
    {
        let st = if row.status >= 400 {
            theme.err()
        } else {
            theme.ok()
        };
        let secs = row.timestamp_secs % 86_400;
        let ts = format!(
            "{:02}:{:02}:{:02} ",
            secs / 3600,
            (secs % 3600) / 60,
            secs % 60
        );
        log_lines.push(Line::from(vec![
            Span::styled(ts, theme.dim()),
            Span::styled(format!("{:<6} ", row.method), theme.ember()),
            Span::styled(format!("{:<24} ", row.path), theme.base()),
            Span::styled(format!("{} ", row.status), st),
            Span::styled(format!("{:.1} ms", row.latency_ms), theme.muted()),
        ]));
    }
    if log_lines.is_empty() {
        log_lines.push(Line::from(Span::styled(
            "No requests logged yet. Start server and send a request.",
            theme.dim(),
        )));
    }
    f.render_widget(
        Paragraph::new(log_lines).block(
            Block::default()
                .title(Span::styled(
                    format!(" Request Log ({}) ", app.server.logs.len()),
                    theme.ember(),
                ))
                .borders(Borders::ALL)
                .border_style(theme.border_style(false))
                .style(theme.base()),
        ),
        rows[2],
    );
}
