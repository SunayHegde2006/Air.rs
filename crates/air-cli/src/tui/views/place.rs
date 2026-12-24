use crate::tui::app::App;
use crate::tui::discovery::format_bytes;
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
            Constraint::Length(6),
        ])
        .split(area);

    let plan = &app.place_plan;
    let usable_vram = app.place_hw.usable_vram_bytes();
    let vram_used = plan.vram_used_bytes();
    let over = vram_used > usable_vram;

    f.render_widget(
        Paragraph::new(format!(
            "Model: {}  ·  GPU: {} ({} usable)  ·  RAM: {}  ·  CPU: {}T  ·  [m] Model  [o] Path  [←/→] Tier  [r] Rec  [s] Save",
            plan.model_name,
            app.place_hw.gpu_name,
            format_bytes(usable_vram),
            format_bytes(app.place_hw.ram_bytes),
            app.place_hw.cpu_threads,
        ))
        .block(
            Block::default()
                .title(Span::styled(
                    " Hardware-Aware Placement Override (10) · GPU VRAM / CPU SIMD / System RAM / NVMe SSD ",
                    theme.accent(),
                ))
                .borders(Borders::ALL)
                .border_style(theme.border_style(true))
                .style(theme.surface()),
        ),
        rows[0],
    );

    let header =
        Row::new(["Component", "Size", "Recommended", "Assigned", "State"]).style(theme.ember());
    let data_rows: Vec<Row<'_>> = plan
        .components
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let is_sel = i == app.place_idx;
            let is_rec = c.tier == c.recommended_tier;
            let st = if is_sel {
                theme.row_selected()
            } else if !is_rec {
                theme.ember()
            } else {
                theme.base()
            };
            Row::new(vec![
                Cell::from(c.component.as_str()),
                Cell::from(format_bytes(c.bytes)),
                Cell::from(c.recommended_tier.label()),
                Cell::from(format!("< {} >", c.tier.label())),
                Cell::from(if is_rec { "★ rec" } else { "✎ custom" }),
            ])
            .style(st)
        })
        .collect();
    let widths = [
        Constraint::Percentage(40),
        Constraint::Percentage(12),
        Constraint::Percentage(16),
        Constraint::Percentage(19),
        Constraint::Percentage(13),
    ];
    f.render_widget(
        Table::new(data_rows, widths).header(header).block(
            Block::default()
                .title(Span::styled(
                    " Components (↑/↓ select · ←/→ or Space cycle hardware tier) ",
                    theme.ember(),
                ))
                .borders(Borders::ALL)
                .border_style(theme.border_style(true))
                .style(theme.base()),
        ),
        rows[1],
    );

    let ratio = if usable_vram > 0 {
        (vram_used as f64 / usable_vram as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let bottom = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Length(3)])
        .split(rows[2]);

    f.render_widget(
        Gauge::default()
            .block(
                Block::default()
                    .title(Span::styled(
                        if over {
                            " ⚠ VRAM Budget Exceeded (move a component to CPU SIMD / RAM / NVMe) "
                        } else {
                            " VRAM Budget Used "
                        },
                        if over { theme.err() } else { theme.ok() },
                    ))
                    .borders(Borders::ALL)
                    .border_style(if over {
                        theme.err()
                    } else {
                        theme.border_style(false)
                    })
                    .style(theme.surface()),
            )
            .gauge_style(if over { theme.err() } else { theme.accent() })
            .ratio(ratio)
            .label(format!(
                "{} / {} VRAM  ·  {} RAM/CPU  ·  {} NVMe",
                format_bytes(vram_used),
                format_bytes(usable_vram),
                format_bytes(plan.ram_or_cpu_bytes()),
                format_bytes(plan.nvme_bytes()),
            )),
        bottom[0],
    );

    let cmp = &plan.comparison;
    let ctx_lbl = if plan.context_len >= 1024 && plan.context_len.is_multiple_of(1024) {
        format!("{}K", plan.context_len / 1024)
    } else {
        plan.context_len.to_string()
    };
    let rs = &app.runtime_stats;
    let exp_txt = if rs.live_expert_total_calls > 0 {
        let tag = if rs.expert_split_is_live {
            "Exp"
        } else {
            "Exp~"
        };
        format!(
            " · {tag}={}/{}",
            rs.live_expert_hits_vram, rs.live_expert_calls_cpu
        )
    } else {
        String::new()
    };
    let ice_txt = format!(
        " · Duo={}/{} · Radix={}/{} · NVMe={}{}",
        rs.duo_retrieval_heads,
        rs.duo_streaming_heads,
        rs.radix_hits,
        rs.radix_misses,
        format_bytes(rs.nvme_spill_bytes),
        if rs.nvme_direct_io { "(DIO)" } else { "" },
    );
    let note = format!(
        "KV@{ctx_lbl}: {} -> {} -> {} | GPU Q4={}(v3={}) PTQ1={} SWA={} GDN={} Gph={} · mmap={} · f32={} · Cache={}{exp_txt}{ice_txt} | {}",
        format_bytes(cmp.naive_vram_kv_bytes),
        format_bytes(cmp.strata_vram_kv_bytes),
        format_bytes(cmp.air_vram_kv_bytes),
        rs.gpu_q4_matvecs,
        rs.gpu_q4_prefill_batches,
        rs.gpu_ptq1_0_matvecs,
        rs.gpu_swa_decodes,
        rs.gpu_gdn_steps,
        rs.gpu_graph_replays,
        rs.cpu_packed_matvecs,
        rs.cpu_f32_matvecs,
        rs.gdn_cache_hits,
        plan.data_source,
    );
    f.render_widget(
        Paragraph::new(Line::from(Span::styled(note, theme.dim()))).wrap(Wrap { trim: true }),
        bottom[1],
    );
}
