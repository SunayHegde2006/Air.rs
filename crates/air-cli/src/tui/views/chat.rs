use crate::tui::app::App;
use crate::tui::theme::Theme;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Gauge, Paragraph, Sparkline, Wrap};
use ratatui::Frame;

pub fn render(f: &mut Frame<'_>, area: Rect, app: &App, theme: &Theme) {
    let body = if area.width >= 100 {
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Min(54), Constraint::Length(28)])
            .split(area);
        render_sidebar(f, cols[1], app, theme);
        cols[0]
    } else {
        area
    };

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(5),
            Constraint::Length(1),
            Constraint::Length(4),
        ])
        .split(body);

    // Transcript
    let mut lines: Vec<Line<'_>> = Vec::new();
    if !app.system_prompt.trim().is_empty() {
        lines.push(Line::from(vec![
            Span::styled("System: ", theme.dim()),
            Span::styled(app.system_prompt.clone(), theme.muted()),
        ]));
        lines.push(Line::from(""));
    }
    for m in &app.messages {
        let (role_lbl, role_style) = match m.role.as_str() {
            "user" => ("You", theme.ember()),
            "assistant" => ("▲ Air.rs", theme.accent()),
            _ => ("Info", theme.dim()),
        };
        let mut hdr = vec![Span::styled(role_lbl, role_style)];
        if let Some(meta) = &m.meta {
            hdr.push(Span::styled(format!("  [{meta}]"), theme.dim()));
        }
        lines.push(Line::from(hdr));
        for ln in m.content.lines() {
            lines.push(Line::from(format!("  {ln}")));
        }
        if m.content.is_empty() {
            lines.push(Line::from(Span::styled("  …", theme.dim())));
        }
        lines.push(Line::from(""));
    }
    let transcript_block = Block::default()
        .title(Span::styled(" Chat & Run ", theme.accent()))
        .borders(Borders::ALL)
        .border_style(theme.border_style(!app.chat_sidebar_focus))
        .style(theme.base());
    let inner_w = rows[0].width.saturating_sub(2).max(1) as usize;
    let inner_h = rows[0].height.saturating_sub(2) as usize;
    let wrapped_lines: usize = lines
        .iter()
        .map(|ln| {
            let w = ln.width();
            if w == 0 {
                1
            } else {
                w.div_ceil(inner_w)
            }
        })
        .sum();
    let max_scroll = wrapped_lines.saturating_sub(inner_h);
    let scroll_y = max_scroll.saturating_sub(app.chat_scroll.min(max_scroll)) as u16;
    f.render_widget(
        Paragraph::new(lines)
            .block(transcript_block)
            .scroll((scroll_y, 0))
            .wrap(Wrap { trim: false }),
        rows[0],
    );

    // Attachment ribbon
    let att_text = if app.attachments.is_empty() {
        " Attachments: none  (Ctrl+A image/audio/video)".to_string()
    } else {
        format!(
            " Attachments ({}): {}",
            app.attachments.len(),
            app.attachments.join(", ")
        )
    };
    f.render_widget(
        Paragraph::new(att_text).style(theme.surface().fg(theme.fg_muted)),
        rows[1],
    );

    // Input box
    let prompt_title = if app.streaming {
        " Generating (Ctrl+S to stop) "
    } else {
        " Prompt (Enter send · /help · Ctrl+J newline) "
    };
    let input_block = Block::default()
        .title(Span::styled(
            prompt_title,
            if app.streaming {
                theme.ember()
            } else {
                theme.muted()
            },
        ))
        .borders(Borders::ALL)
        .border_style(theme.border_style(!app.chat_sidebar_focus))
        .style(theme.surface());
    let in_w = rows[2].width.saturating_sub(4).max(1) as usize;
    let prompt_txt = format!("> {}█", app.input);
    let prompt_rows: usize = prompt_txt
        .lines()
        .map(|ln| {
            let w = ln.chars().count();
            if w == 0 {
                1
            } else {
                w.div_ceil(in_w)
            }
        })
        .sum();
    let in_scroll = prompt_rows.saturating_sub(2) as u16;
    f.render_widget(
        Paragraph::new(prompt_txt)
            .block(input_block)
            .scroll((in_scroll, 0))
            .wrap(Wrap { trim: false }),
        rows[2],
    );
}

fn render_sidebar(f: &mut Frame<'_>, area: Rect, app: &App, theme: &Theme) {
    let block = Block::default()
        .title(Span::styled(" Runtime ", theme.ember()))
        .borders(Borders::ALL)
        .border_style(theme.border_style(app.chat_sidebar_focus))
        .style(theme.surface());
    let inner = block.inner(area);
    f.render_widget(block, area);

    let sections = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(9),
            Constraint::Length(4),
            Constraint::Length(3),
            Constraint::Min(1),
        ])
        .split(inner);

    let schema_lbl = app
        .json_schema
        .as_deref()
        .map(|_| "active")
        .unwrap_or("(none)");
    let info = vec![
        kv("Model", &app.loaded_model_name, theme),
        kv("Arch", &app.loaded_arch, theme),
        kv("Backend", &app.backend, theme),
        kv("Quant", &app.loaded_quant, theme),
        kv("Spec", &app.speculative, theme),
        kv("Temp", &format!("{:.2}  ◄/►", app.temperature), theme),
        kv("MaxTok", &format!("{}  ▲/▼", app.max_tokens), theme),
        kv(
            "TopK/P",
            &format!("{} / {:.2}", app.top_k, app.top_p),
            theme,
        ),
        kv("Schema", &format!("{schema_lbl} [j]"), theme),
    ];
    f.render_widget(Paragraph::new(info), sections[0]);

    let spark_data: Vec<u64> = if app.tps_history.is_empty() {
        vec![0]
    } else {
        app.tps_history.iter().copied().collect()
    };
    let spark_block = Block::default().title(Span::styled(
        format!("tok/s {:.1}", app.last_tps),
        theme.muted(),
    ));
    f.render_widget(
        Sparkline::default()
            .block(spark_block)
            .data(&spark_data)
            .style(theme.accent()),
        sections[1],
    );

    let vram_ratio = if app.system.total_mem_bytes > 0 {
        let model_sz = app
            .models
            .iter()
            .find(|m| app.loaded_model_path.as_deref() == Some(m.path.to_str().unwrap_or("")))
            .map(|m| m.size_bytes)
            .unwrap_or(0);
        (model_sz as f64 / app.system.total_mem_bytes as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    f.render_widget(
        Gauge::default()
            .block(Block::default().title(Span::styled("Est. Mem Fit", theme.muted())))
            .gauge_style(theme.accent())
            .ratio(vram_ratio),
        sections[2],
    );
    f.render_widget(
        Paragraph::new("e Sys · y Copy · Tab Focus").style(theme.dim()),
        sections[3],
    );
}

fn kv<'a>(k: &'a str, v: &str, theme: &'a Theme) -> Line<'a> {
    Line::from(vec![
        Span::styled(format!("{k:<7}"), theme.dim()),
        Span::styled(v.to_string(), theme.base().bg(theme.bg_surface)),
    ])
}
