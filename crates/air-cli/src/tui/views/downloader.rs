use crate::tui::app::App;
use crate::tui::discovery::{compute_vram_fit, format_bytes, VramFit};
use crate::tui::downloader::selected_download_bytes;
use crate::tui::theme::Theme;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Cell, Gauge, Paragraph, Row, Table, Wrap};
use ratatui::Frame;

pub fn render(f: &mut Frame<'_>, area: Rect, app: &App, theme: &Theme) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(10),
            Constraint::Length(3),
        ])
        .split(area);

    // Search header + HF Auth badge
    let auth_badge = match app.hf_token_masked.as_deref() {
        Some(m) => format!("● HF Auth ({m})"),
        None => "○ Anon (press [t] to set HF_TOKEN & avoid 429 limits)".to_string(),
    };
    let search_txt = if app.dl_searching {
        format!("Searching HuggingFace for '{}'...", app.dl_query)
    } else if app.dl_query.is_empty() {
        format!("[/] Search HF Hub  ·  {auth_badge}")
    } else {
        format!(
            "Query: '{}' ({} repos)  ·  {auth_badge}",
            app.dl_query,
            app.dl_repos.len()
        )
    };
    f.render_widget(
        Paragraph::new(search_txt).block(
            Block::default()
                .title(Span::styled(
                    " Zero-Config HF Downloader · [/] Search · [t] Token · [←/→] Quant · [v] Vision · [m] MTP · [Enter] Pull ",
                    theme.accent(),
                ))
                .borders(Borders::ALL)
                .border_style(theme.border_style(true))
                .style(theme.surface()),
        ),
        rows[0],
    );

    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(46), Constraint::Percentage(54)])
        .split(rows[1]);

    // Left: Repos grouped by Provider + Model
    let header = Row::new(["Provider", "Model", "DLs"]).style(theme.ember());
    let repo_rows: Vec<Row<'_>> = app
        .dl_repos
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let st = if i == app.dl_repo_idx {
                theme.row_selected()
            } else {
                theme.base()
            };
            let dl_s = if r.downloads > 0 {
                format!("{}", r.downloads)
            } else {
                "curated".into()
            };
            Row::new(vec![
                Cell::from(r.provider.as_str()),
                Cell::from(r.model_name.as_str()),
                Cell::from(dl_s),
            ])
            .style(st)
        })
        .collect();
    let widths = [
        Constraint::Percentage(24),
        Constraint::Percentage(60),
        Constraint::Percentage(16),
    ];
    f.render_widget(
        Table::new(repo_rows, widths).header(header).block(
            Block::default()
                .title(Span::styled(" Models & Providers (↑/↓) ", theme.ember()))
                .borders(Borders::ALL)
                .border_style(theme.border_style(true))
                .style(theme.base()),
        ),
        cols[0],
    );

    // Right: Zero-config bundle options (Quant, Vision mmproj, MTP)
    let bundle_lines = if let Some(ref b) = app.dl_active_bundle {
        let mut lines = vec![
            Line::from(vec![
                Span::styled("Repo:      ", theme.ember()),
                Span::raw(b.repo_id.as_str()),
            ]),
            Line::from(vec![
                Span::styled("Provider:  ", theme.ember()),
                Span::raw(b.provider.as_str()),
            ]),
            Line::from(""),
        ];
        if let Some(q) = b.quant_files.get(app.dl_quant_idx) {
            let q_sz = q.size_bytes.unwrap_or(0);
            lines.push(Line::from(vec![
                Span::styled("Quant (←/→): ", theme.accent()),
                Span::raw(format!(
                    "{} ({}) [{}/{}]",
                    q.rfilename,
                    if q_sz > 0 {
                        format_bytes(q_sz)
                    } else {
                        "size unknown".into()
                    },
                    app.dl_quant_idx + 1,
                    b.quant_files.len()
                )),
            ]));
        } else {
            lines.push(Line::from(Span::styled(
                "Quant: none found (no .gguf files)",
                theme.dim(),
            )));
        }

        // Vision toggle
        let vis_lbl = if !b.has_vision() {
            "not available in this repo".to_string()
        } else if app.dl_mmproj_idx == 0 {
            format!(
                "OFF  ({} available — press [v] to toggle)",
                b.mmproj_files.len()
            )
        } else {
            let mm = &b.mmproj_files[app.dl_mmproj_idx - 1];
            let sz = mm
                .size_bytes
                .map(format_bytes)
                .unwrap_or_else(|| "?".into());
            format!("ON: {} ({sz})  [v] cycle", mm.rfilename)
        };
        lines.push(Line::from(vec![
            Span::styled(
                "Vision [v]:  ",
                if b.has_vision() {
                    theme.ok()
                } else {
                    theme.dim()
                },
            ),
            Span::raw(vis_lbl),
        ]));

        // MTP toggle
        let mtp_lbl = if !b.has_mtp() {
            "not available in this repo".to_string()
        } else if app.dl_include_mtp {
            let m = &b.mtp_files[0];
            let sz = m.size_bytes.map(format_bytes).unwrap_or_else(|| "?".into());
            format!("ON: {} ({sz})  [m] toggle", m.rfilename)
        } else {
            format!(
                "OFF ({} available — press [m] to toggle)",
                b.mtp_files.len()
            )
        };
        lines.push(Line::from(vec![
            Span::styled(
                "MTP [m]:     ",
                if b.has_mtp() { theme.ok() } else { theme.dim() },
            ),
            Span::raw(mtp_lbl),
        ]));

        let tot =
            selected_download_bytes(b, app.dl_quant_idx, app.dl_mmproj_idx, app.dl_include_mtp);
        if tot > 0 {
            let fit = compute_vram_fit(tot, app.system.total_mem_bytes);
            let (fit_lbl, fit_style) = match fit {
                VramFit::Fits => ("✓ Fits VRAM", theme.ok()),
                VramFit::Tight => ("! Tight VRAM", theme.ember()),
                VramFit::Offload => ("× RAM/NVMe Offload", theme.err()),
            };
            lines.push(Line::from(""));
            lines.push(Line::from(vec![
                Span::styled("Total:       ", theme.ember()),
                Span::raw(format!("{}  ·  ", format_bytes(tot))),
                Span::styled(fit_lbl, fit_style),
            ]));
        }
        lines.push(Line::from(""));
        let all_files: Vec<String> = b
            .quant_files
            .iter()
            .chain(b.mmproj_files.iter())
            .chain(b.mtp_files.iter())
            .map(|f| f.rfilename.clone())
            .collect();
        let compat = air_engine::placement::assess_hf_compatibility(&b.repo_id, &all_files);
        let (compat_lbl, compat_style) = match compat.level {
            air_engine::placement::CompatLevel::Native => ("✓ Native", theme.ok()),
            air_engine::placement::CompatLevel::GenericFallback => {
                ("! Generic ArchSpec fallback", theme.ember())
            }
            air_engine::placement::CompatLevel::Unsupported => ("× Unsupported quant", theme.err()),
        };
        lines.push(Line::from(vec![
            Span::styled("Compat:      ", theme.ember()),
            Span::styled(compat_lbl, compat_style),
            Span::raw(format!(" — {}", compat.arch_note)),
        ]));
        lines.push(Line::from(Span::styled(
            format!(
                "             {}  ·  {}",
                compat.quant_note, compat.action_hint
            ),
            theme.dim(),
        )));
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "[Enter] Resumable bundle download (Range + 429 retry) -> ~/.air-rs/hub/",
            theme.accent(),
        )));
        lines
    } else {
        vec![
            Line::from("Loading repository file metadata..."),
            Line::from("Press [Enter] to fetch files from HuggingFace Hub."),
        ]
    };

    f.render_widget(
        Paragraph::new(bundle_lines)
            .block(
                Block::default()
                    .title(Span::styled(
                        " Bundle Config (Zero-Config) ",
                        theme.accent(),
                    ))
                    .borders(Borders::ALL)
                    .border_style(theme.border_style(false))
                    .style(theme.surface()),
            )
            .wrap(Wrap { trim: false }),
        cols[1],
    );

    // Bottom progress gauge
    let (ratio, lbl) = if let Some((ref name, done, total)) = app.download_progress {
        let r = total
            .filter(|&t| t > 0)
            .map(|t| (done as f64 / t as f64).clamp(0.0, 1.0))
            .unwrap_or(0.5);
        (
            r,
            format!(
                "{name} · {}{}",
                format_bytes(done),
                total
                    .map(|t| format!(" / {}", format_bytes(t)))
                    .unwrap_or_default()
            ),
        )
    } else {
        (0.0, "Idle — ready to download".to_string())
    };
    f.render_widget(
        Gauge::default()
            .block(
                Block::default()
                    .title(Span::styled(
                        " Download Progress (^S Cancel) ",
                        theme.ember(),
                    ))
                    .borders(Borders::ALL)
                    .border_style(theme.border_style(app.download_progress.is_some()))
                    .style(theme.surface()),
            )
            .gauge_style(theme.accent())
            .ratio(ratio)
            .label(lbl),
        rows[2],
    );
}
