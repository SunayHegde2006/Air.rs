#[cfg(test)]
mod tests;

pub mod app;
pub mod connect;
pub mod discovery;
pub mod downloader;
pub mod drafters;
pub mod theme;
pub mod tune;
pub mod ui;
pub mod views;
pub mod worker;

use crate::system::collect_system_snapshot;
use crate::tui::app::App;
use crate::tui::theme::Theme;
use crate::tui::worker::spawn_worker;
use air_core::error::Result;
use air_core::text::chat_template::{ChatMessage, ChatTemplateFormatter};
use air_core::tokenizer::Tokenizer;
use air_core::types::TokenId;
use air_engine::pipeline::ExecutionEngine;
use air_engine::sampler::SamplingParams;
use crossterm::event::{self, Event, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;
use std::io::{self, BufRead, Write};
use std::time::{Duration, Instant};

struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen)?;
        let prev_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let _ = disable_raw_mode();
            let _ = execute!(io::stdout(), LeaveAlternateScreen);
            prev_hook(info);
        }));
        Ok(Self)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen);
    }
}

fn encode_base64_osc52(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(T[((n >> 18) & 63) as usize] as char);
        out.push(T[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            T[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            T[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn emit_osc52(text: &str) {
    let encoded = encode_base64_osc52(text.as_bytes());
    let mut stdout = io::stdout();
    let _ = write!(stdout, "\x1b]52;c;{encoded}\x07");
    let _ = stdout.flush();
}

pub fn run_tui(initial_model: Option<String>) -> Result<()> {
    let _guard = TerminalGuard::enter()?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend)?;
    terminal.clear()?;

    let theme = Theme::brand();
    let sys = collect_system_snapshot();
    let mut app = App::new(sys, initial_model);
    let rt_handle = tokio::runtime::Handle::current();
    let worker = spawn_worker(rt_handle);

    for cmd in app.pending_cmds.drain(..) {
        let _ = worker.cmd_tx.send(cmd);
    }

    let tick_rate = Duration::from_millis(16);
    while !app.should_quit {
        app.tick = app.tick.wrapping_add(1);
        while let Ok(ev) = worker.event_rx.try_recv() {
            app.apply_event(ev);
        }
        if let Some(copy_text) = app.pending_copy.take() {
            emit_osc52(&copy_text);
        }

        terminal.draw(|f| ui::render(f, &app, &theme))?;

        if event::poll(tick_rate)? {
            if let Event::Key(key) = event::read()? {
                if key.kind != KeyEventKind::Press {
                    continue;
                }
                app.update_key(key);
                for cmd in app.pending_cmds.drain(..) {
                    let _ = worker.cmd_tx.send(cmd);
                }
            }
        }
    }

    app.request_cancel();
    worker.shutdown();
    Ok(())
}

pub struct TerminalUi;

impl TerminalUi {
    /// Line-oriented interactive fallback kept for explicit `air-rs run <model>` without `--prompt`.
    pub fn run_interactive_session(
        model_name: &str,
        chat_model_type: &str,
        engine: &mut ExecutionEngine,
        tokenizer: Option<&dyn Tokenizer>,
        system_prompt: Option<&str>,
        params: &SamplingParams,
        max_tokens: usize,
    ) -> Result<()> {
        println!("Starting interactive chat session for model: {model_name}");
        if let Some(sys) = system_prompt {
            println!("System prompt active ({} chars)", sys.len());
        }
        println!("Type '/exit' or '/quit' to leave.\n");

        let stdin = io::stdin();
        let mut stdout = io::stdout();
        let vocab_size = engine.forward_engine().config.vocab_size.max(1) as u32;
        let mut conversation: Vec<ChatMessage> = Vec::new();

        loop {
            print!("User> ");
            stdout.flush()?;

            let mut input = String::new();
            if stdin.lock().read_line(&mut input)? == 0 {
                break;
            }

            let trimmed = input.trim();
            if trimmed == "/exit" || trimmed == "/quit" {
                break;
            }
            if trimmed.is_empty() {
                continue;
            }

            conversation.push(ChatMessage {
                role: "user".to_string(),
                content: trimmed.to_string(),
            });
            let full_prompt = ChatTemplateFormatter::format_for_model(
                chat_model_type,
                &conversation,
                system_prompt.filter(|s| !s.is_empty()),
            )?;
            let mut history: Vec<TokenId> = if let Some(tok) = tokenizer {
                let ids = tok.encode(&full_prompt, true)?;
                if ids.is_empty() {
                    vec![1 % vocab_size]
                } else {
                    ids
                }
            } else {
                full_prompt
                    .bytes()
                    .take(128)
                    .map(|b| (b as u32 + 1) % vocab_size)
                    .collect()
            };
            if history.is_empty() {
                history.push(1 % vocab_size);
            }

            let t0 = Instant::now();
            let mut generated = Vec::with_capacity(max_tokens);
            let mut reply = String::new();
            print!("\nAssistant> ");
            stdout.flush()?;
            for _ in 0..max_tokens.max(1) {
                let tok = engine.step(&mut history, params)?;
                generated.push(tok);
                let piece = if let Some(t) = tokenizer {
                    t.decode(&[tok]).unwrap_or_else(|_| format!(" {tok}"))
                } else {
                    format!("token_{tok} ")
                };
                reply.push_str(&piece);
                print!("{piece}");
                stdout.flush()?;
                if tokenizer.and_then(|t| t.eos_token_id()) == Some(tok) {
                    break;
                }
            }
            let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
            let tps = generated.len() as f64 / elapsed;
            println!("\n[{tps:.2} tok/s · {} tokens]\n", generated.len());
            conversation.push(ChatMessage {
                role: "assistant".to_string(),
                content: reply,
            });
        }

        Ok(())
    }
}
