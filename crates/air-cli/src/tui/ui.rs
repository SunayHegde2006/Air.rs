use crate::tui::app::{App, Modal, View};
use crate::tui::theme::Theme;
use crate::tui::views;
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::Modifier;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, List, ListItem, Paragraph, Wrap};
use ratatui::Frame;

pub fn render(f: &mut Frame<'_>, app: &App, theme: &Theme) {
    let area = f.area();
    f.render_widget(Block::default().style(theme.base()), area);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Min(8),
            Constraint::Length(1),
        ])
        .split(area);

    render_top_bar(f, chunks[0], app, theme);

    match app.view {
        View::Chat => views::chat::render(f, chunks[1], app, theme),
        View::Models => views::models::render(f, chunks[1], app, theme),
        View::Quantize => views::quantize::render(f, chunks[1], app, theme),
        View::Server => views::server::render(f, chunks[1], app, theme),
        View::Bench => views::bench::render(f, chunks[1], app, theme),
        View::Connect => views::connect::render(f, chunks[1], app, theme),
        View::Tune => views::tune::render(f, chunks[1], app, theme),
        View::Drafters => views::drafters::render(f, chunks[1], app, theme),
        View::Download => views::downloader::render(f, chunks[1], app, theme),
        View::Place => views::place::render(f, chunks[1], app, theme),
    }

    render_status_bar(f, chunks[2], app, theme);

    if !matches!(app.modal, Modal::None) {
        render_modal(f, area, app, theme);
    }
}

fn short_tab_label(v: View) -> &'static str {
    match v {
        View::Chat => "Ch",
        View::Models => "Md",
        View::Quantize => "Qz",
        View::Server => "Sv",
        View::Bench => "Bn",
        View::Connect => "Cn",
        View::Tune => "Tn",
        View::Drafters => "Dr",
        View::Download => "Dl",
        View::Place => "Pl",
    }
}

fn render_top_bar(f: &mut Frame<'_>, area: Rect, app: &App, theme: &Theme) {
    let narrow = area.width < 96;
    let medium = !narrow && area.width < 138;
    let mut left_spans = vec![
        Span::styled(" ▲ ", theme.accent()),
        Span::styled(
            if narrow {
                format!("Air.rs v{} ", env!("CARGO_PKG_VERSION"))
            } else {
                format!("Air.rs v{}  ", env!("CARGO_PKG_VERSION"))
            },
            theme.chrome().add_modifier(Modifier::BOLD),
        ),
    ];
    for v in View::ALL {
        let lbl = if narrow {
            format!("{} ", v.index())
        } else if medium {
            format!("{} {} ", v.index(), short_tab_label(v))
        } else {
            format!(" {} {} ", v.index(), v.label())
        };
        if app.view == v {
            left_spans.push(Span::styled(lbl, theme.tab_active()));
        } else {
            left_spans.push(Span::styled(lbl, theme.tab_inactive()));
        }
        left_spans.push(Span::styled(" ", theme.chrome()));
    }

    let srv_dot = if app.server.running {
        Span::styled(format!("● :{}", app.server.port), theme.ok())
    } else {
        Span::styled("○ off", theme.dim())
    };
    let right_spans = vec![
        Span::styled(
            format!(
                "{} · {} ",
                app.loaded_model_name,
                app.backend.to_uppercase()
            ),
            theme.ember(),
        ),
        srv_dot,
        Span::styled(" ", theme.chrome()),
    ];

    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Min(30),
            Constraint::Length(if narrow {
                28
            } else if medium {
                34
            } else {
                40
            }),
        ])
        .split(area);
    f.render_widget(
        Paragraph::new(Line::from(left_spans)).style(theme.chrome()),
        cols[0],
    );
    f.render_widget(
        Paragraph::new(Line::from(right_spans))
            .alignment(Alignment::Right)
            .style(theme.chrome()),
        cols[1],
    );
}

fn render_status_bar(f: &mut Frame<'_>, area: Rect, app: &App, theme: &Theme) {
    let hint = match app.view {
        View::Chat => {
            "Enter Send · ^J NL · ^E Edit · ^A Attach · ^S Stop · ^R Reset · Tab Side · ^P Cmds"
        }
        View::Models => "Enter Load · p Pull · q Quant · s Serve · e Eval · + Dir · d Del · r Scan",
        View::Quantize => "↑/↓ Src · ←/→ Format · Enter Quantize · c Chat · e Eval · ^S Cancel",
        View::Server => "Tab Field · Enter/^Space Toggle · ^T Snippet · ^Y Copy · ^X Mask",
        View::Bench => "←/→ Sub-tab · Enter Run · +/- Iters · ^L Pool · ^N Norm · ^P Cmds",
        View::Connect => "↑/↓ App · c Copy · w Write (.bak) · h Check · k Key · ^P Cmds",
        View::Tune => "Enter Start · s Stop (safe) · a Apply winner · 1-9 Views · ^P Cmds",
        View::Drafters => "↑/↓ Select · Tab Pane · Enter Swap/Pull · l Load ckpt · x Clear · 1-9",
        View::Download => {
            "/ Search · t Token · ↑/↓ Repo · ←/→ Quant · v Vision · m MTP · Enter Pull · ^S"
        }
        View::Place => "↑/↓ Comp · ←/→/Space Tier · m Model · o Path · r Rec · s Save · 1-9/0",
    };

    let right = if let Some((msg, is_err, ts)) = &app.toast {
        if ts.elapsed().as_secs() < 5 {
            Span::styled(
                format!(" {msg} "),
                if *is_err { theme.err() } else { theme.ok() },
            )
        } else {
            status_right(app, theme)
        }
    } else {
        status_right(app, theme)
    };

    let right_w = if area.width < 95 { 24 } else { 36 };
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(20), Constraint::Length(right_w)])
        .split(area);
    f.render_widget(
        Paragraph::new(hint).style(theme.chrome().fg(theme.fg_muted)),
        cols[0],
    );
    f.render_widget(
        Paragraph::new(Line::from(right))
            .alignment(Alignment::Right)
            .style(theme.chrome()),
        cols[1],
    );
}

fn status_right<'a>(app: &'a App, theme: &'a Theme) -> Span<'a> {
    if let Some(lbl) = &app.busy_label {
        const SPIN: [char; 4] = ['⠋', '⠙', '⠹', '⠸'];
        let ch = SPIN[(app.tick as usize) % SPIN.len()];
        Span::styled(format!("{ch} {lbl}"), theme.ember())
    } else if app.last_tps > 0.0 {
        Span::styled(format!("{:.1} tok/s ", app.last_tps), theme.accent())
    } else {
        Span::styled("? Help · 1-9,0 ", theme.dim())
    }
}

pub fn centered_rect(area: Rect, pct_x: u16, height: u16) -> Rect {
    let w = area
        .width
        .saturating_mul(pct_x)
        .saturating_div(100)
        .max(36)
        .min(area.width);
    let h = height.min(area.height);
    let x = area.x + (area.width.saturating_sub(w)) / 2;
    let y = area.y + (area.height.saturating_sub(h)) / 2;
    Rect::new(x, y, w, h)
}

fn render_modal(f: &mut Frame<'_>, area: Rect, app: &App, theme: &Theme) {
    match &app.modal {
        Modal::None => {}
        Modal::Help => {
            let box_area = centered_rect(area, 88, 18);
            f.render_widget(Clear, box_area);
            let lines = vec![
                Line::from(Span::styled("Global", theme.accent())),
                Line::from("  1-9,0 (Alt+1..0)   Switch views (8 Drafters · 9 Download · 0 Place)"),
                Line::from("  Ctrl+P             Command palette (fuzzy jump)"),
                Line::from("  Ctrl+S / Ctrl+C    Cancel active job / quit"),
                Line::from("  ? / F1             Toggle this help overlay"),
                Line::from(""),
                Line::from(Span::styled("Chat", theme.accent())),
                Line::from("  ^E edit last · ^J newline · ^A attach · ^R reset"),
                Line::from("  /model <path>  /system <txt>  /temp <0..2>  /spec <name>"),
                Line::from("  /schema        /copy (OSC52)  /save <md>    /reset  /quit"),
                Line::from(""),
                Line::from(Span::styled("Brand Palette", theme.ember())),
                Line::from("  #181820 · #282830 · #E74D07 · #F57C20"),
                Line::from(Span::styled("  Esc / Enter to close", theme.dim())),
            ];
            let block = Block::default()
                .title(Span::styled(
                    " ▲ Air.rs Keyboard Reference ",
                    theme.accent(),
                ))
                .borders(Borders::ALL)
                .border_style(theme.border_style(true))
                .style(theme.surface());
            f.render_widget(
                Paragraph::new(lines)
                    .block(block)
                    .wrap(Wrap { trim: false }),
                box_area,
            );
        }
        Modal::Palette { query, selected } => {
            let box_area = centered_rect(area, 64, 15);
            f.render_widget(Clear, box_area);
            let items = app.build_palette_items(query);
            let rows = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Length(3), Constraint::Min(3)])
                .split(box_area);
            let input_block = Block::default()
                .title(Span::styled(" ▲ Command Palette ", theme.accent()))
                .borders(Borders::ALL)
                .border_style(theme.border_style(true))
                .style(theme.surface());
            f.render_widget(
                Paragraph::new(format!("> {query}█")).block(input_block),
                rows[0],
            );
            let visible = 10usize;
            let start = (*selected + 1).saturating_sub(visible);
            let list_items: Vec<ListItem<'_>> = items
                .iter()
                .enumerate()
                .skip(start)
                .take(visible)
                .map(|(i, it)| {
                    let st = if i == *selected {
                        theme.row_selected()
                    } else {
                        theme.surface()
                    };
                    ListItem::new(Line::from(vec![
                        Span::styled(format!("[{:7}] ", it.category), theme.ember()),
                        Span::raw(it.label.clone()),
                    ]))
                    .style(st)
                })
                .collect();
            let list_block = Block::default()
                .borders(Borders::LEFT | Borders::RIGHT | Borders::BOTTOM)
                .border_style(theme.border_style(true))
                .style(theme.surface());
            f.render_widget(List::new(list_items).block(list_block), rows[1]);
        }
        Modal::SystemPrompt { buf } => render_text_modal(f, area, " System Prompt ", buf, theme),
        Modal::JsonSchema { buf } => {
            render_text_modal(f, area, " JSON Schema (empty clears) ", buf, theme)
        }
        Modal::AddDir { buf } => {
            render_text_modal(f, area, " Add Model Scan Directory ", buf, theme)
        }
        Modal::PullModel { buf } => {
            render_text_modal(f, area, " Pull HuggingFace Spec or URL ", buf, theme)
        }
        Modal::AttachFile { buf } => {
            render_text_modal(f, area, " Attach Image/Audio/Video Path ", buf, theme)
        }
        Modal::HfSearch { buf } => {
            render_text_modal(f, area, " Search HuggingFace GGUF Models ", buf, theme)
        }
        Modal::LoadDrafterCkpt { buf } => {
            render_text_modal(f, area, " Drafter SafeTensors Checkpoint Path ", buf, theme)
        }
        Modal::PlaceModel { buf } => {
            render_text_modal(
                f,
                area,
                " Plan Model Path (.gguf or SafeTensors dir) ",
                buf,
                theme,
            )
        }
        Modal::HfToken { buf } => {
            let masked: String = "•".repeat(buf.chars().count());
            render_text_modal(
                f,
                area,
                " HuggingFace API Token (saved 0600 to ~/.air-rs/hf_token) ",
                &masked,
                theme,
            )
        }
        Modal::ConfirmDelete { idx } => {
            let box_area = centered_rect(area, 56, 7);
            f.render_widget(Clear, box_area);
            let name = app
                .models
                .get(*idx)
                .map(|m| m.name.as_str())
                .unwrap_or("model");
            let block = Block::default()
                .title(Span::styled(" Confirm Delete ", theme.err()))
                .borders(Borders::ALL)
                .border_style(theme.err())
                .style(theme.surface());
            let txt =
                format!("Delete '{name}' from disk?\n\nPress [y] to confirm or [n]/Esc to cancel.");
            f.render_widget(
                Paragraph::new(txt).block(block).wrap(Wrap { trim: false }),
                box_area,
            );
        }
    }
}

fn render_text_modal(f: &mut Frame<'_>, area: Rect, title: &str, buf: &str, theme: &Theme) {
    let box_area = centered_rect(area, 64, 5);
    f.render_widget(Clear, box_area);
    let block = Block::default()
        .title(Span::styled(title, theme.accent()))
        .borders(Borders::ALL)
        .border_style(theme.border_style(true))
        .style(theme.surface());
    f.render_widget(
        Paragraph::new(format!("{buf}█"))
            .block(block)
            .wrap(Wrap { trim: false }),
        box_area,
    );
}
