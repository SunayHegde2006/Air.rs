use super::app::{App, BenchSubTab, Modal, QuantFormat, ServerLogRow, View, WorkerEvent};
use super::discovery::{compute_vram_fit, estimate_quant_bytes, VramFit};
use super::encode_base64_osc52;
use super::theme::Theme;
use super::ui;
use crate::system::SystemSnapshot;
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::backend::TestBackend;
use ratatui::style::Color;
use ratatui::Terminal;
use std::sync::atomic::Ordering;

fn mock_system() -> SystemSnapshot {
    SystemSnapshot {
        backend: "CUDA".to_string(),
        device_name: "RTX 3060".to_string(),
        compute_cap: Some((8, 6)),
        total_mem_bytes: 12 * 1024 * 1024 * 1024,
        compute_units: 28,
        l2_cache_bytes: 2 * 1024 * 1024,
        bus_width_bits: 192,
        peak_bandwidth_gbps: 360.0,
        is_cuda: true,
    }
}

fn buffer_text(term: &Terminal<TestBackend>) -> String {
    let buf = term.backend().buffer();
    let mut s = String::new();
    for y in 0..buf.area.height {
        for x in 0..buf.area.width {
            s.push_str(buf[(x, y)].symbol());
        }
        s.push('\n');
    }
    s
}

#[test]
fn test_all_five_views_render_at_80x24_and_120x36() {
    let theme = Theme::from_no_color(false);
    // Confirm Air.rs banner hex colors are preserved verbatim.
    assert_eq!(theme.bg_canvas, Color::Rgb(24, 24, 32));
    assert_eq!(theme.accent, Color::Rgb(231, 77, 7));

    let mut app = App::new(mock_system(), None);
    app.server.logs.push_front(ServerLogRow {
        timestamp_secs: 1,
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        status: 200,
        latency_ms: 42.3,
    });

    for (w, h) in [(80u16, 24u16), (120u16, 36u16)] {
        for view in View::ALL {
            app.view = view;
            let mut term = Terminal::new(TestBackend::new(w, h)).unwrap();
            term.draw(|f| ui::render(f, &app, &theme)).unwrap();
            let text = buffer_text(&term);
            assert!(
                text.contains("Air.rs v2.1.0"),
                "missing header on {view:?} {w}x{h}"
            );
            if w == 120 {
                assert!(
                    text.contains("8 Dr") && text.contains("9 Dl"),
                    "medium 120-col header should show short tab labels:\n{text}"
                );
            }
        }
    }

    // Palette & Help modals + NO_COLOR theme
    let no_color = Theme::from_no_color(true);
    assert_eq!(no_color.accent, Color::Reset);
    app.modal = Modal::Palette {
        query: "quant".into(),
        selected: 0,
    };
    let mut term = Terminal::new(TestBackend::new(80, 24)).unwrap();
    term.draw(|f| ui::render(f, &app, &no_color)).unwrap();
    assert!(buffer_text(&term).contains("Command Palette"));

    app.modal = Modal::Help;
    term.draw(|f| ui::render(f, &app, &theme)).unwrap();
    assert!(buffer_text(&term).contains("Keyboard Reference"));
    assert!(buffer_text(&term).contains("#E74D07"));
}

#[test]
fn test_key_flows_cross_view_handoffs_and_cancel() {
    let mut app = App::new(mock_system(), None);

    // Ctrl+P opens palette, typing filters, Esc closes
    app.update_key(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL));
    assert!(matches!(app.modal, Modal::Palette { .. }));
    app.update_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
    assert!(matches!(app.modal, Modal::None));

    // Slash command updates temperature
    app.input = "/temp 0.25".into();
    app.submit_chat();
    assert!((app.temperature - 0.25).abs() < 1e-4);

    // Streaming Ctrl+S sets cancel flag
    app.streaming = true;
    app.update_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL));
    assert!(app.cancel_flag.load(Ordering::Relaxed));

    // Switch to Bench sub-tabs and Quantize formats
    app.apply_event(WorkerEvent::GenerationDone {
        tokens: 8,
        elapsed_secs: 0.5,
        tok_per_sec: 16.0,
        cancelled: true,
    });
    assert!(!app.streaming);
    app.view = View::Quantize;
    let start_fmt = app.quant_format;
    app.update_key(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE));
    assert_ne!(app.quant_format, start_fmt);
    assert_eq!(QuantFormat::default_ptq().bpw(), 1.75);
    assert!(air_uqe::QUANT_FORMATS.len() >= 60);
    app.update_key(KeyEvent::new(KeyCode::Char(']'), KeyModifiers::NONE));
    assert_ne!(app.quant_format.family(), start_fmt.family());

    app.view = View::Bench;
    app.update_key(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE));
    assert_eq!(app.bench_subtab, BenchSubTab::Perplexity);
}

#[test]
fn test_vram_fit_quant_projection_and_osc52() {
    assert_eq!(compute_vram_fit(4_000, 10_000), VramFit::Fits);
    assert_eq!(compute_vram_fit(8_000, 10_000), VramFit::Tight);
    assert_eq!(compute_vram_fit(12_000, 10_000), VramFit::Offload);

    let f16 = 16_000_000_000u64;
    let ptq = estimate_quant_bytes(f16, 16.0, 1.75);
    assert_eq!(ptq, 1_750_000_000);

    assert_eq!(encode_base64_osc52(b"Air.rs"), "QWlyLnJz");
}

#[test]
fn test_adversarial_regressions_fixed() {
    let mut app = App::new(mock_system(), None);

    // 1. Embed text input accepts h, l, p, n without switching tab or cycling settings.
    app.view = View::Bench;
    app.bench_subtab = BenchSubTab::Embed;
    app.embed_text_a.clear();
    for ch in "help plan".chars() {
        app.update_key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
    }
    assert_eq!(app.bench_subtab, BenchSubTab::Embed);
    assert_eq!(app.embed_text_a, "help plan");
    assert_eq!(app.embed_pooling, "mean");
    assert!(app.embed_normalize);
    app.update_key(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::CONTROL));
    assert_eq!(app.embed_pooling, "cls");

    // 2. /temp NaN is rejected and does not poison temperature.
    app.temperature = 0.7;
    app.input = "/temp NaN".into();
    app.submit_chat();
    assert!((app.temperature - 0.7).abs() < 1e-4);

    // 3. submit_chat preserves typed prompt when no model is loaded yet.
    app.models.clear();
    app.loaded_model_path = None;
    app.input = "keep my prompt".into();
    app.submit_chat();
    assert_eq!(app.input, "keep my prompt");

    // 4. Per-job cancel tokens are isolated (minting new token doesn't reset old one).
    app.streaming = true;
    app.update_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL));
    let old_token = std::sync::Arc::clone(&app.cancel_flag);
    assert!(old_token.load(Ordering::Relaxed));
    app.apply_event(WorkerEvent::GenerationDone {
        tokens: 1,
        elapsed_secs: 0.1,
        tok_per_sec: 10.0,
        cancelled: true,
    });
    app.loaded_model_path = Some("dummy".into());
    app.input = "next".into();
    app.submit_chat();
    assert!(
        old_token.load(Ordering::Relaxed),
        "old job token must stay cancelled"
    );
    assert!(
        !app.cancel_flag.load(Ordering::Relaxed),
        "new job token must start false"
    );

    // 5. Top bar exposes server dot even at 80x24 compact width.
    let theme = Theme::from_no_color(false);
    let mut term = Terminal::new(TestBackend::new(80, 24)).unwrap();
    app.server.running = true;
    app.server.port = 8080;
    term.draw(|f| ui::render(f, &app, &theme)).unwrap();
    let txt = buffer_text(&term);
    assert!(
        txt.contains("● :8080"),
        "server indicator clipped at 80x24:\n{txt}"
    );

    // 6. Server error clears running flag.
    app.apply_event(WorkerEvent::Error {
        context: "Server".into(),
        message: "bind failed".into(),
    });
    assert!(!app.server.running);
}

#[test]
fn test_place_switches_to_real_model() {
    let fixtures_root =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let mut app = App::new(mock_system(), None);
    app.extra_roots.push(fixtures_root);
    app.refresh_models();
    app.view = View::Place;

    // 1. Cycle discovered model via [m] -> loads real fixture header without reading weights.
    assert!(!app.models.is_empty(), "expected local fixture models");
    let before = app.place_plan.model_name.clone();
    app.place_overrides.insert(
        "Attention + Mixers + Norms".to_string(),
        air_engine::placement::HardwareTier::SystemRam,
    );
    app.update_key(KeyEvent::new(KeyCode::Char('m'), KeyModifiers::NONE));
    assert_ne!(app.place_plan.model_name, before);
    assert!(app.place_plan.data_source.contains("REAL MODEL DIMS"));
    assert!(
        app.place_overrides.is_empty(),
        "switching models must clear stale overrides"
    );

    // 2. Custom path modal via [o] loads any SafeTensors dir or .gguf header.
    let llama_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/llama")
        .display()
        .to_string();
    app.update_key(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::NONE));
    assert!(matches!(app.modal, Modal::PlaceModel { .. }));
    if let Modal::PlaceModel { ref mut buf } = app.modal {
        buf.clear();
    }
    for ch in llama_dir.chars() {
        app.update_key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
    }
    app.update_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert_eq!(app.place_plan.model_name, "llama");
    assert!(app.place_plan.data_source.contains("REAL MODEL DIMS"));

    // 3. Invalid path reports error toast without corrupting current plan.
    app.update_key(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::NONE));
    if let Modal::PlaceModel { ref mut buf } = app.modal {
        buf.clear();
    }
    for ch in "/nonexistent/model.gguf".chars() {
        app.update_key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
    }
    app.update_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert_eq!(app.place_plan.model_name, "llama");
    assert!(app.toast.as_ref().is_some_and(|(_, is_err, _)| *is_err));

    // 4. WorkerEvent::ModelLoaded automatically syncs 0 Place to the loaded model's real config.
    let cfg = air_core::ops::forward::ForwardConfig::from_hf_config_json(
        &std::fs::read_to_string(std::path::Path::new(&llama_dir).join("config.json")).unwrap(),
    )
    .unwrap();
    app.apply_event(WorkerEvent::ModelLoaded {
        path: llama_dir,
        name: "loaded-llama".into(),
        arch: "llama".into(),
        vocab_size: cfg.vocab_size,
        hidden_size: cfg.hidden_size,
        speculative: "ngram".into(),
        has_tokenizer: false,
        config: Box::new(cfg),
    });
    assert_eq!(app.place_plan.model_name, "loaded-llama");
    assert!(app.place_plan.data_source.contains("REAL MODEL DIMS"));

    // 5. Render check shows [m] Model and [o] Path controls.
    let theme = Theme::from_no_color(false);
    let mut term = Terminal::new(TestBackend::new(140, 36)).unwrap();
    term.draw(|f| ui::render(f, &app, &theme)).unwrap();
    let txt = buffer_text(&term);
    assert!(txt.contains("[m] Model") && txt.contains("[o] Path"));
    assert!(txt.contains("loaded-llama"));
}

#[test]
#[ignore]
fn generate_tui_demo_svg() {
    use super::app::ChatEntry;
    use std::fmt::Write as _;

    let (cols, rows) = (110u16, 26u16);
    let (cw, ch) = (8.0f32, 16.0f32);
    let pad = 16.0f32;
    let title_h = 34.0f32;
    let svg_w = cols as f32 * cw + pad * 2.0;
    let svg_h = rows as f32 * ch + pad * 2.0 + title_h;

    let color_hex = |c: Color, default: &str| -> String {
        match c {
            Color::Rgb(r, g, b) => format!("#{r:02X}{g:02X}{b:02X}"),
            _ => default.to_string(),
        }
    };
    let esc = |s: &str| -> String {
        let mut out = String::with_capacity(s.len());
        for ch in s.chars() {
            match ch {
                '&' => out.push_str("&amp;"),
                '<' => out.push_str("&lt;"),
                '>' => out.push_str("&gt;"),
                '"' => out.push_str("&quot;"),
                _ => out.push(ch),
            }
        }
        out
    };

    let theme = Theme::from_no_color(false);
    let mut app = App::new(mock_system(), None);

    let render_frame = |app: &App| -> String {
        let mut term = Terminal::new(TestBackend::new(cols, rows)).unwrap();
        term.draw(|f| ui::render(f, app, &theme)).unwrap();
        let buf = term.backend().buffer();
        let mut g = String::new();
        for y in 0..rows {
            let py = title_h + pad + y as f32 * ch;
            // Background runs
            let mut x = 0u16;
            while x < cols {
                let bg = color_hex(buf[(x, y)].bg, "#181820");
                let start = x;
                while x < cols && color_hex(buf[(x, y)].bg, "#181820") == bg {
                    x += 1;
                }
                if bg != "#181820" {
                    let _ = writeln!(
                        g,
                        "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"{bg}\"/>",
                        pad + start as f32 * cw,
                        py,
                        (x - start) as f32 * cw,
                        ch
                    );
                }
            }
            // Foreground styled runs (skip blank spaces)
            let mut x = 0u16;
            while x < cols {
                let sym = buf[(x, y)].symbol();
                if sym == " " {
                    x += 1;
                    continue;
                }
                let fg = color_hex(buf[(x, y)].fg, "#F8F8F8");
                let bold = buf[(x, y)]
                    .modifier
                    .contains(ratatui::style::Modifier::BOLD);
                let start = x;
                let mut run = String::new();
                while x < cols {
                    let cell = &buf[(x, y)];
                    let cfg = color_hex(cell.fg, "#F8F8F8");
                    let cbold = cell.modifier.contains(ratatui::style::Modifier::BOLD);
                    if cfg != fg || cbold != bold {
                        break;
                    }
                    run.push_str(cell.symbol());
                    x += 1;
                }
                let trimmed = run.trim_end();
                if !trimmed.is_empty() {
                    let weight = if bold { " font-weight=\"bold\"" } else { "" };
                    let _ = writeln!(
                        g,
                        "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"{fg}\"{weight}>{}</text>",
                        pad + start as f32 * cw,
                        py + 12.2,
                        esc(trimmed)
                    );
                }
            }
        }
        g
    };

    // Frame 0: Models & Pull (real auto-scanned fixtures)
    app.view = View::Models;
    let f0 = render_frame(&app);

    // Frame 1: Chat & Run streaming
    app.view = View::Chat;
    app.streaming = true;
    app.messages = vec![
        ChatEntry {
            role: "user".into(),
            content: "Explain why Air.rs avoids PCIe weight streaming on MoE.".into(),
            meta: None,
        },
        ChatEntry {
            role: "assistant".into(),
            content: "Hot routed experts stay pinned in VRAM while cold experts run in-place via AVX-512F/AVX2/NEON on System RAM — moving only ~4 KiB f16 activations instead of multi-MB expert weights.".into(),
            meta: Some("CUDA + AVX-512F · TurboQuant KV".into()),
        },
    ];
    let f1 = render_frame(&app);

    // Frame 2: Server Control live
    app.streaming = false;
    app.view = View::Server;
    app.server.running = true;
    app.server.bound_addr = Some("http://127.0.0.1:8080".into());
    app.server.logs.push_front(ServerLogRow {
        timestamp_secs: 12,
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        status: 200,
        latency_ms: 42.3,
    });
    let f2 = render_frame(&app);

    // Frame 3: Hardware-aware Placement override
    app.view = View::Place;
    let f3 = render_frame(&app);

    let frames = [
        ("2 Models · Auto-discovered", f0, "1;0;0;0;1"),
        ("1 Chat · Streaming", f1, "0;1;0;0;0"),
        ("4 Serve · OpenAI/Anthropic API", f2, "0;0;1;0;0"),
        ("0 Place · Tiered Hardware Map", f3, "0;0;0;1;0"),
    ];
    let mut svg = String::new();
    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {svg_w:.0} {svg_h:.0}\" width=\"{svg_w:.0}\" height=\"{svg_h:.0}\">"
    );
    let _ = writeln!(
        svg,
        "  <style>text{{font-family:'JetBrains Mono','Fira Code',ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12.5px;white-space:pre}}</style>"
    );
    let _ = writeln!(
        svg,
        "  <rect width=\"100%\" height=\"100%\" rx=\"12\" fill=\"#181820\" stroke=\"#3B3B48\" stroke-width=\"1.5\"/>"
    );
    let _ = writeln!(
        svg,
        "  <rect x=\"0\" y=\"0\" width=\"{svg_w:.0}\" height=\"{title_h:.0}\" rx=\"12\" fill=\"#101018\"/>"
    );
    let _ = writeln!(
        svg,
        "  <rect x=\"0\" y=\"22\" width=\"{svg_w:.0}\" height=\"12\" fill=\"#101018\"/>"
    );
    let _ = writeln!(
        svg,
        "  <circle cx=\"20\" cy=\"17\" r=\"5.5\" fill=\"#E74D07\"/>"
    );
    let _ = writeln!(
        svg,
        "  <circle cx=\"38\" cy=\"17\" r=\"5.5\" fill=\"#F57C20\"/>"
    );
    let _ = writeln!(
        svg,
        "  <circle cx=\"56\" cy=\"17\" r=\"5.5\" fill=\"#4ADE80\"/>"
    );
    let _ = writeln!(
        svg,
        "  <text x=\"{:.1}\" y=\"21\" text-anchor=\"middle\" fill=\"#A0A4B0\">air-rs v2.1.0 — real ratatui TestBackend capture (10-view TUI · #181820 / #E74D07)</text>",
        svg_w / 2.0
    );
    for (idx, (_label, body, values)) in frames.iter().enumerate() {
        let init_op = if idx == 0 { "1" } else { "0" };
        let _ = writeln!(svg, "  <g opacity=\"{init_op}\">");
        let _ = writeln!(
            svg,
            "    <animate attributeName=\"opacity\" dur=\"16s\" repeatCount=\"indefinite\" calcMode=\"discrete\" keyTimes=\"0;0.25;0.5;0.75;1\" values=\"{values}\"/>"
        );
        svg.push_str(body);
        let _ = writeln!(svg, "  </g>");
    }
    let _ = writeln!(svg, "</svg>");

    let out_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/tui_demo.svg");
    std::fs::write(&out_path, svg).unwrap();
    println!(
        "WROTE {} bytes to {}",
        out_path.metadata().unwrap().len(),
        out_path.display()
    );
}
