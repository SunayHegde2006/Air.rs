use crate::bench::BenchResult;
use crate::system::SystemSnapshot;
use crate::tui::discovery::{format_bytes, scan_models, ModelEntry};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum View {
    Chat,
    Models,
    Quantize,
    Server,
    Bench,
    Connect,
    Tune,
    Drafters,
    Download,
    Place,
}

impl View {
    pub const ALL: [Self; 10] = [
        Self::Chat,
        Self::Models,
        Self::Quantize,
        Self::Server,
        Self::Bench,
        Self::Connect,
        Self::Tune,
        Self::Drafters,
        Self::Download,
        Self::Place,
    ];

    pub fn index(self) -> usize {
        match self {
            Self::Chat => 1,
            Self::Models => 2,
            Self::Quantize => 3,
            Self::Server => 4,
            Self::Bench => 5,
            Self::Connect => 6,
            Self::Tune => 7,
            Self::Drafters => 8,
            Self::Download => 9,
            Self::Place => 0,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Chat => "Chat",
            Self::Models => "Models",
            Self::Quantize => "Quantize",
            Self::Server => "Serve",
            Self::Bench => "Bench",
            Self::Connect => "Connect",
            Self::Tune => "Tune",
            Self::Drafters => "Drafters",
            Self::Download => "Download",
            Self::Place => "Place",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct QuantFormat(pub &'static air_uqe::QuantFormatSpec);

impl PartialEq for QuantFormat {
    fn eq(&self, other: &Self) -> bool {
        self.0.name == other.0.name
    }
}

impl Eq for QuantFormat {}

impl QuantFormat {
    pub fn default_ptq() -> Self {
        Self(air_uqe::find_format_spec("PTQ1_0").unwrap_or(&air_uqe::QUANT_FORMATS[0]))
    }

    pub fn cli_name(self) -> &'static str {
        self.0.name
    }

    pub fn bpw(self) -> f32 {
        self.0.bpw
    }

    pub fn block_size(self) -> usize {
        self.0.block_size
    }

    pub fn family(self) -> air_uqe::FamilyId {
        self.0.family
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchSubTab {
    Bench,
    Perplexity,
    Embed,
}

impl BenchSubTab {
    pub fn next(self) -> Self {
        match self {
            Self::Bench => Self::Perplexity,
            Self::Perplexity => Self::Embed,
            Self::Embed => Self::Bench,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            Self::Bench => Self::Embed,
            Self::Perplexity => Self::Bench,
            Self::Embed => Self::Perplexity,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Bench => "Bench",
            Self::Perplexity => "Perplexity",
            Self::Embed => "Embed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnippetTab {
    Curl,
    OpenAiPython,
    LangChain,
    LlamaIndex,
}

impl SnippetTab {
    pub fn next(self) -> Self {
        match self {
            Self::Curl => Self::OpenAiPython,
            Self::OpenAiPython => Self::LangChain,
            Self::LangChain => Self::LlamaIndex,
            Self::LlamaIndex => Self::Curl,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Curl => "curl",
            Self::OpenAiPython => "OpenAI Py",
            Self::LangChain => "LangChain",
            Self::LlamaIndex => "LlamaIndex",
        }
    }
}

#[derive(Debug, Clone)]
pub enum Modal {
    None,
    Help,
    Palette { query: String, selected: usize },
    SystemPrompt { buf: String },
    JsonSchema { buf: String },
    AddDir { buf: String },
    PullModel { buf: String },
    ConfirmDelete { idx: usize },
    AttachFile { buf: String },
    HfSearch { buf: String },
    LoadDrafterCkpt { buf: String },
    HfToken { buf: String },
    PlaceModel { buf: String },
}

#[derive(Debug, Clone)]
pub struct ChatEntry {
    pub role: String,
    pub content: String,
    pub meta: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ServerLogRow {
    pub timestamp_secs: u64,
    pub method: String,
    pub path: String,
    pub status: u16,
    pub latency_ms: f64,
}

#[derive(Debug, Clone)]
pub struct ServerForm {
    pub host: String,
    pub port: u16,
    pub model_path: String,
    pub tls_cert: String,
    pub tls_key: String,
    pub api_key: String,
    pub mask_key: bool,
    pub rate_limit_rpm: String,
    pub active_field: usize,
    pub running: bool,
    pub bound_addr: Option<String>,
    pub snippet_tab: SnippetTab,
    pub logs: VecDeque<ServerLogRow>,
}

impl Default for ServerForm {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
            model_path: String::new(),
            tls_cert: String::new(),
            tls_key: String::new(),
            api_key: String::new(),
            mask_key: true,
            rate_limit_rpm: String::new(),
            active_field: 0,
            running: false,
            bound_addr: None,
            snippet_tab: SnippetTab::Curl,
            logs: VecDeque::new(),
        }
    }
}

impl ServerForm {
    pub const FIELD_COUNT: usize = 7;

    pub fn scheme(&self) -> &'static str {
        if !self.tls_cert.trim().is_empty() && !self.tls_key.trim().is_empty() {
            "https"
        } else {
            "http"
        }
    }

    pub fn endpoint_url(&self) -> String {
        let addr = self
            .bound_addr
            .clone()
            .unwrap_or_else(|| format!("{}:{}", self.host, self.port));
        format!("{}://{addr}", self.scheme())
    }

    pub fn active_snippet(&self) -> String {
        let url = self.endpoint_url();
        let model = if self.model_path.is_empty() {
            "air-model"
        } else {
            std::path::Path::new(&self.model_path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("air-model")
        };
        let auth_hdr = if self.api_key.trim().is_empty() {
            String::new()
        } else {
            " -H \"Authorization: Bearer $AIR_API_KEY\"".to_string()
        };
        match self.snippet_tab {
            SnippetTab::Curl => format!(
                "curl -X POST {url}/v1/chat/completions \\\n  -H \"Content-Type: application/json\"{auth_hdr} \\\n  -d '{{\"model\":\"{model}\",\"messages\":[{{\"role\":\"user\",\"content\":\"Hello\"}}],\"stream\":true}}'"
            ),
            SnippetTab::OpenAiPython => format!(
                "from openai import OpenAI\nclient = OpenAI(base_url=\"{url}/v1\", api_key=\"air-local\")\nresp = client.chat.completions.create(\n    model=\"{model}\", messages=[{{\"role\": \"user\", \"content\": \"Hello\"}}]\n)\nprint(resp.choices[0].message.content)"
            ),
            SnippetTab::LangChain => format!(
                "from langchain_air_rs import AirRsChatModel\nllm = AirRsChatModel(base_url=\"{url}/v1\", model=\"{model}\")\nprint(llm.invoke(\"Hello\"))"
            ),
            SnippetTab::LlamaIndex => format!(
                "from llama_index.llms.air_rs import AirRsLLM\nllm = AirRsLLM(base_url=\"{url}/v1\", model=\"{model}\")\nprint(llm.complete(\"Hello\"))"
            ),
        }
    }
}

#[derive(Debug, Clone)]
pub enum WorkerCmd {
    LoadModel {
        path: String,
        speculative: String,
    },
    Generate {
        chat_model_type: String,
        messages: Vec<(String, String)>,
        system_prompt: String,
        attachments: Vec<String>,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        max_tokens: usize,
        json_schema: Option<String>,
        cancel: Arc<AtomicBool>,
    },
    PullModel {
        spec: String,
        cancel: Arc<AtomicBool>,
    },
    Quantize {
        input: String,
        output: String,
        format: QuantFormat,
        cancel: Arc<AtomicBool>,
    },
    RunBench {
        model: Option<String>,
        iterations: usize,
    },
    EvalPerplexity {
        model: String,
        file: String,
        context: usize,
        chunks: usize,
        cancel: Arc<AtomicBool>,
    },
    RunEmbed {
        model: String,
        text_a: String,
        text_b: String,
        pooling: String,
        normalize: bool,
    },
    StartServer {
        host: String,
        port: u16,
        model_path: Option<String>,
        tls_cert: Option<String>,
        tls_key: Option<String>,
        api_keys: Vec<String>,
        rate_limit_rpm: Option<u32>,
    },
    StopServer,
    ProbeHarness {
        harness_id: String,
        host: String,
        port: u16,
        model_id: String,
        api_key: String,
    },
    RunTune {
        model_path: Option<String>,
        tokens_per_run: usize,
        cancel: Arc<AtomicBool>,
    },
    SetDrafter {
        strategy: String,
        checkpoint: Option<String>,
    },
    HfSearch {
        query: String,
    },
    ApplyPlacement(air_engine::placement::ModelPlacementPlan),
    HfFetchBundle {
        repo_id: String,
    },
    HfDownloadBundle {
        repo_id: String,
        files: Vec<String>,
        attach_to_drafter: Option<String>,
        cancel: Arc<AtomicBool>,
    },
}

#[derive(Debug, Clone)]
pub enum WorkerEvent {
    ModelLoaded {
        path: String,
        name: String,
        arch: String,
        vocab_size: usize,
        hidden_size: usize,
        speculative: String,
        has_tokenizer: bool,
        config: Box<air_core::ops::forward::ForwardConfig>,
    },
    Token {
        text: String,
        tok_per_sec: f64,
    },
    GenerationDone {
        tokens: usize,
        elapsed_secs: f64,
        tok_per_sec: f64,
        cancelled: bool,
    },
    PullProgress {
        spec: String,
        downloaded: u64,
        total: Option<u64>,
    },
    PullDone {
        spec: String,
        path: String,
    },
    QuantProgress {
        tensor: String,
        index: usize,
        total: usize,
    },
    QuantDone {
        output: String,
        manifest: String,
        bytes: usize,
        tensors: usize,
    },
    BenchDone(BenchResult),
    PplProgress {
        chunk: usize,
        total: usize,
        ppl: f64,
    },
    PplDone {
        chunks: usize,
        ppl: f64,
    },
    EmbedDone {
        dim: usize,
        norm_a: f32,
        norm_b: f32,
        cosine: f32,
    },
    ServerStarted {
        bound_addr: String,
    },
    ServerStopped,
    ServerLog(ServerLogRow),
    HarnessProbed {
        harness_id: String,
        status: String,
    },
    TuneProgress {
        idx: usize,
        total: usize,
        label: String,
        eta_secs: Option<f64>,
    },
    TuneDone(Option<crate::tui::tune::TuneReport>),
    DrafterSwapped {
        strategy: String,
        has_weights: bool,
        checkpoint: Option<String>,
    },
    HfSearchDone {
        query: String,
        repos: Vec<air_core::model::hub::HfRepoSummary>,
    },
    RuntimeStats(air_engine::pipeline::RuntimeTierStats),
    HfBundleReady(air_core::model::hub::HfModelBundle),
    HfDownloadProgress {
        file: String,
        downloaded: u64,
        total: Option<u64>,
    },
    HfDownloadDone {
        repo_id: String,
        dir: String,
        attach_to_drafter: Option<String>,
    },
    Error {
        context: String,
        message: String,
    },
}

#[derive(Debug, Clone)]
pub struct PaletteItem {
    pub label: String,
    pub category: &'static str,
    pub action: PaletteAction,
}

#[derive(Debug, Clone)]
pub enum PaletteAction {
    SwitchView(View),
    LoadModel(String),
    SelectBackend(&'static str),
    SelectSpec(&'static str),
    SelectQuant(QuantFormat),
    ResetChat,
    OpenHelp,
    Quit,
}

#[derive(Debug, Clone)]
pub struct App {
    pub should_quit: bool,
    pub view: View,
    pub modal: Modal,
    pub system: SystemSnapshot,
    pub backend: String,
    pub speculative: String,
    pub extra_roots: Vec<PathBuf>,
    pub models: Vec<ModelEntry>,
    pub selected_model_idx: usize,
    pub loaded_model_path: Option<String>,
    pub loaded_model_name: String,
    pub loaded_arch: String,
    pub loaded_vocab: usize,
    pub loaded_hidden: usize,
    pub loaded_quant: String,
    pub loaded_has_tokenizer: bool,

    // Chat state
    pub messages: Vec<ChatEntry>,
    pub system_prompt: String,
    pub input: String,
    pub chat_scroll: usize,
    pub streaming: bool,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub max_tokens: usize,
    pub json_schema: Option<String>,
    pub attachments: Vec<String>,
    pub tps_history: VecDeque<u64>,
    pub last_tps: f64,
    pub chat_sidebar_focus: bool,

    // Quantize state
    pub quant_source_idx: usize,
    pub quant_format: QuantFormat,
    pub quant_output: String,
    pub quant_last_manifest: Option<String>,
    pub quant_progress: Option<(String, usize, usize)>,
    pub quant_last_summary: Option<String>,

    // Pull state
    pub pull_progress: Option<(String, u64, Option<u64>)>,

    // Server state
    pub server: ServerForm,

    // Bench / Eval / Embed state
    pub bench_subtab: BenchSubTab,
    pub bench_iterations: usize,
    pub bench_last: Option<BenchResult>,
    pub bench_prev: Option<BenchResult>,
    pub ppl_file: String,
    pub ppl_context: usize,
    pub ppl_chunks: usize,
    pub ppl_curve: VecDeque<u64>,
    pub ppl_last: Option<f64>,
    pub ppl_progress: Option<(usize, usize)>,
    pub embed_text_a: String,
    pub embed_text_b: String,
    pub embed_pooling: String,
    pub embed_normalize: bool,
    pub embed_last: Option<(usize, f32, f32, f32)>,
    pub embed_focus: usize,

    // Connect (harnesses) state
    pub connect_idx: usize,
    pub connect_show_key: bool,
    pub connect_status: HashMap<String, String>,

    // Tune (Strata-style sweep) state
    pub tune_running: bool,
    pub tune_progress: Option<(usize, usize, String, Option<f64>)>,
    pub tune_report: Option<crate::tui::tune::TuneReport>,

    // Drafters ([8]) state
    pub drafters_focus: usize,
    pub drafters_strat_idx: usize,
    pub drafters_hf_idx: usize,
    pub drafter_checkpoints: HashMap<String, String>,

    // Zero-config HF Download ([9]) state
    pub dl_query: String,
    pub dl_searching: bool,
    pub dl_repos: Vec<air_core::model::hub::HfRepoSummary>,
    pub dl_repo_idx: usize,
    pub dl_starter_bundles: Vec<air_core::model::hub::HfModelBundle>,
    pub dl_active_bundle: Option<air_core::model::hub::HfModelBundle>,
    pub dl_quant_idx: usize,
    pub dl_mmproj_idx: usize,
    pub dl_include_mtp: bool,
    pub download_progress: Option<(String, u64, Option<u64>)>,
    pub hf_token_masked: Option<String>,

    // Hardware Placement ([0]) state
    pub place_hw: air_engine::placement::HardwareBudget,
    pub place_plan: air_engine::placement::ModelPlacementPlan,
    pub place_idx: usize,
    pub place_model_idx: usize,
    pub place_overrides: HashMap<String, air_engine::placement::HardwareTier>,
    pub runtime_stats: air_engine::pipeline::RuntimeTierStats,

    // Shared job / feedback chrome
    pub busy_label: Option<String>,
    pub toast: Option<(String, bool, Instant)>,
    pub pending_cmds: Vec<WorkerCmd>,
    pub pending_copy: Option<String>,
    pub cancel_flag: Arc<AtomicBool>,
    pub tick: u64,
}

impl App {
    pub fn new(system: SystemSnapshot, initial_model: Option<String>) -> Self {
        let models = scan_models(&[], system.total_mem_bytes);
        let default_backend = if system.is_cuda { "cuda" } else { "cpu" }.to_string();
        let quant_output = "models/quantized.bin".to_string();
        let ppl_file = if PathBuf::from("README.md").exists() {
            "README.md".to_string()
        } else {
            String::new()
        };
        let mut app = Self {
            should_quit: false,
            view: View::Chat,
            modal: Modal::None,
            backend: default_backend,
            speculative: "auto".to_string(),
            extra_roots: Vec::new(),
            models,
            selected_model_idx: 0,
            loaded_model_path: None,
            loaded_model_name: "(none)".to_string(),
            loaded_arch: "-".to_string(),
            loaded_vocab: 0,
            loaded_hidden: 0,
            loaded_quant: "-".to_string(),
            loaded_has_tokenizer: false,
            system: system.clone(),
            messages: vec![ChatEntry {
                role: "system".to_string(),
                content: "Welcome to Air.rs v2.1.0. Press [2] Models or Ctrl+P to load a model, then type below.".to_string(),
                meta: None,
            }],
            system_prompt: "Concise, accurate technical assistant.".to_string(),
            input: String::new(),
            chat_scroll: 0,
            streaming: false,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            max_tokens: 128,
            json_schema: None,
            attachments: Vec::new(),
            tps_history: VecDeque::new(),
            last_tps: 0.0,
            chat_sidebar_focus: false,
            quant_source_idx: 0,
            quant_format: QuantFormat::default_ptq(),
            quant_output,
            quant_last_manifest: None,
            quant_progress: None,
            quant_last_summary: None,
            pull_progress: None,
            server: ServerForm::default(),
            bench_subtab: BenchSubTab::Bench,
            bench_iterations: 20,
            bench_last: None,
            bench_prev: None,
            ppl_file,
            ppl_context: 128,
            ppl_chunks: 4,
            ppl_curve: VecDeque::new(),
            ppl_last: None,
            ppl_progress: None,
            embed_text_a: "Memory-fluid quantized LLM inference".to_string(),
            embed_text_b: "Efficient low-bit neural language runtime".to_string(),
            embed_pooling: "mean".to_string(),
            embed_normalize: true,
            embed_last: None,
            embed_focus: 0,
            connect_idx: 0,
            connect_show_key: false,
            connect_status: HashMap::new(),
            tune_running: false,
            tune_progress: None,
            tune_report: None,
            drafters_focus: 0,
            drafters_strat_idx: 0,
            drafters_hf_idx: 0,
            drafter_checkpoints: HashMap::new(),
            dl_query: String::new(),
            dl_searching: false,
            dl_repos: crate::tui::downloader::starter_repos(),
            dl_repo_idx: 0,
            dl_starter_bundles: crate::tui::downloader::starter_bundles(),
            dl_active_bundle: crate::tui::downloader::starter_bundles().into_iter().next(),
            dl_quant_idx: 0,
            dl_mmproj_idx: 0,
            dl_include_mtp: false,
            download_progress: None,
            hf_token_masked: air_core::model::hub::resolve_hf_token(None)
                .map(|t| air_core::model::hub::mask_hf_token(&t)),
            place_hw: air_engine::placement::HardwareBudget {
                gpu_name: system.device_name.clone(),
                vram_bytes: if system.total_mem_bytes > 0 {
                    system.total_mem_bytes
                } else {
                    12 * 1024 * 1024 * 1024
                },
                cpu_threads: std::thread::available_parallelism().map_or(8, |n| n.get()),
                ..Default::default()
            },
            place_plan: {
                let hw = air_engine::placement::HardwareBudget {
                    gpu_name: system.device_name.clone(),
                    vram_bytes: if system.total_mem_bytes > 0 {
                        system.total_mem_bytes
                    } else {
                        12 * 1024 * 1024 * 1024
                    },
                    cpu_threads: std::thread::available_parallelism().map_or(8, |n| n.get()),
                    ..Default::default()
                };
                let cfg = air_core::ops::forward::ForwardConfig::new(
                    air_core::arch::primitives::ArchSpec {
                        mixer: air_core::arch::primitives::Mixer::GatedDeltaNet {
                            d_state: 128,
                            channel_gate: false,
                        },
                        kv_sharing: air_core::arch::primitives::KvSharing::Grouped(8),
                        position: air_core::arch::primitives::Position::RopePartial {
                            theta: 1_000_000.0,
                            dim: 32,
                        },
                        norm: air_core::arch::primitives::Norm::RmsNormZeroCentered,
                        norm_place: air_core::arch::primitives::NormPlace::Pre,
                        ffn: air_core::arch::primitives::Ffn::MoeShared {
                            n_routed: 256,
                            n_shared: 1,
                            k: 8,
                            router: air_core::arch::primitives::Router::Softmax,
                        },
                        gate: air_core::arch::primitives::Gate::OutputGate,
                        logit_xform: air_core::arch::primitives::LogitXform::None,
                        flags: air_core::arch::primitives::Flags::QK_NORM
                            | air_core::arch::primitives::Flags::MTP_HEADS,
                        layer_pattern: air_core::arch::primitives::LayerPattern::Periodic {
                            period: 4,
                            global_at: 3,
                        },
                    },
                    248_320,
                    2048,
                    512,
                    40,
                    16,
                    2,
                    256,
                );
                air_engine::placement::plan_placement(
                    "Qwen4-35B-A3B (example)",
                    &cfg,
                    &hw,
                    32768,
                    4.5,
                    902_822_144,
                    2_000_000_000,
                    2_006_805_984,
                )
            },
            place_idx: 0,
            place_model_idx: 0,
            place_overrides: HashMap::new(),
            runtime_stats: air_engine::pipeline::RuntimeTierStats::default(),
            busy_label: None,
            toast: None,
            pending_cmds: Vec::new(),
            pending_copy: None,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            tick: 0,
        };
        if let Some(m) = initial_model {
            app.request_load_model(m);
        } else if let Some(first) = app.models.first() {
            app.server.model_path = first.path.display().to_string();
        }
        // Automatically switch 0 Place away from the example if a real downloaded model exists.
        if let Some(idx) = app.models.iter().position(|m| !m.is_fixture) {
            let p = app.models[idx].path.display().to_string();
            let bpw = app.models[idx].bpw as f64;
            if app.load_place_model_from_path(&p, Some(bpw)).is_ok() {
                app.place_model_idx = idx;
            }
        }
        app
    }

    pub fn refresh_models(&mut self) {
        self.models = scan_models(&self.extra_roots, self.system.total_mem_bytes);
        if self.selected_model_idx >= self.models.len() {
            self.selected_model_idx = self.models.len().saturating_sub(1);
        }
        if self.quant_source_idx >= self.models.len() {
            self.quant_source_idx = self.models.len().saturating_sub(1);
        }
    }

    pub fn set_toast(&mut self, msg: impl Into<String>, is_err: bool) {
        self.toast = Some((msg.into(), is_err, Instant::now()));
    }

    pub fn request_load_model(&mut self, path: String) {
        self.busy_label = Some(format!("Loading {path}..."));
        self.pending_cmds.push(WorkerCmd::LoadModel {
            path,
            speculative: self.speculative.clone(),
        });
    }

    pub fn request_cancel(&mut self) {
        self.cancel_flag.store(true, Ordering::Relaxed);
        self.set_toast("Cancellation requested", false);
    }

    fn mint_cancel_token(&mut self) -> Arc<AtomicBool> {
        let tok = Arc::new(AtomicBool::new(false));
        self.cancel_flag = Arc::clone(&tok);
        tok
    }

    fn update_quant_output_preview(&mut self) {
        if let Some(src) = self.models.get(self.quant_source_idx) {
            self.quant_output = format!(
                "models/{}_{}.bin",
                src.name.replace(' ', "_"),
                self.quant_format.cli_name()
            );
        }
    }

    pub fn build_palette_items(&self, query: &str) -> Vec<PaletteItem> {
        let mut items = vec![
            PaletteItem {
                label: "View: Chat & Run".into(),
                category: "view",
                action: PaletteAction::SwitchView(View::Chat),
            },
            PaletteItem {
                label: "View: Models & Pull".into(),
                category: "view",
                action: PaletteAction::SwitchView(View::Models),
            },
            PaletteItem {
                label: "View: Quantize Studio".into(),
                category: "view",
                action: PaletteAction::SwitchView(View::Quantize),
            },
            PaletteItem {
                label: "View: Server Control".into(),
                category: "view",
                action: PaletteAction::SwitchView(View::Server),
            },
            PaletteItem {
                label: "View: System, Bench & Eval".into(),
                category: "view",
                action: PaletteAction::SwitchView(View::Bench),
            },
            PaletteItem {
                label: "View: Connect Harnesses (16 apps)".into(),
                category: "view",
                action: PaletteAction::SwitchView(View::Connect),
            },
            PaletteItem {
                label: "View: Launch Tuning (Strata-style)".into(),
                category: "view",
                action: PaletteAction::SwitchView(View::Tune),
            },
            PaletteItem {
                label: "View: 8 Drafters (swap & pull speculative)".into(),
                category: "view",
                action: PaletteAction::SwitchView(View::Drafters),
            },
            PaletteItem {
                label: "View: 9 Download (zero-config HF Hub)".into(),
                category: "view",
                action: PaletteAction::SwitchView(View::Download),
            },
            PaletteItem {
                label: "View: 0 Place (override GPU/CPU/RAM/NVMe)".into(),
                category: "view",
                action: PaletteAction::SwitchView(View::Place),
            },
            PaletteItem {
                label: "Chat: Reset conversation".into(),
                category: "cmd",
                action: PaletteAction::ResetChat,
            },
            PaletteItem {
                label: "Help: Keyboard shortcuts".into(),
                category: "cmd",
                action: PaletteAction::OpenHelp,
            },
            PaletteItem {
                label: "Quit Air.rs".into(),
                category: "cmd",
                action: PaletteAction::Quit,
            },
        ];
        for m in &self.models {
            items.push(PaletteItem {
                label: format!("Load model: {} ({})", m.name, m.arch),
                category: "model",
                action: PaletteAction::LoadModel(m.path.display().to_string()),
            });
        }
        for b in ["auto", "cuda", "rocm", "metal", "wgpu", "cpu"] {
            items.push(PaletteItem {
                label: format!("Backend: {b}"),
                category: "backend",
                action: PaletteAction::SelectBackend(b),
            });
        }
        for s in [
            "auto",
            "mtp",
            "eagle",
            "eagle3",
            "dspark",
            "dflash",
            "dflash2",
            "medusa",
            "lookahead",
            "ngram",
        ] {
            items.push(PaletteItem {
                label: format!("Speculative: {s}"),
                category: "spec",
                action: PaletteAction::SelectSpec(s),
            });
        }
        for f in air_uqe::QUANT_FORMATS {
            let qf = QuantFormat(f);
            items.push(PaletteItem {
                label: format!(
                    "Quant [{}]: {} ({:.3} bpw)",
                    air_uqe::family_label(f.family),
                    qf.cli_name(),
                    qf.bpw()
                ),
                category: "quant",
                action: PaletteAction::SelectQuant(qf),
            });
        }
        let q = query.trim().to_ascii_lowercase();
        if q.is_empty() {
            items
        } else {
            items
                .into_iter()
                .filter(|it| {
                    it.label.to_ascii_lowercase().contains(&q) || it.category.contains(q.as_str())
                })
                .collect()
        }
    }

    pub fn update_key(&mut self, key: KeyEvent) {
        // Global quit / cancel
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            if self.streaming || self.busy_label.is_some() {
                self.request_cancel();
            } else {
                self.should_quit = true;
            }
            return;
        }
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('p') {
            self.modal = Modal::Palette {
                query: String::new(),
                selected: 0,
            };
            return;
        }
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('s') {
            if self.streaming || self.busy_label.is_some() {
                self.request_cancel();
            }
            return;
        }

        // Modal captures all input
        if !matches!(self.modal, Modal::None) {
            self.handle_modal_key(key);
            return;
        }

        // Global view shortcuts (when not typing inside text fields)
        let typing_in_chat = self.view == View::Chat && !self.chat_sidebar_focus;
        let typing_in_server = self.view == View::Server;
        let typing_in_embed = self.view == View::Bench && self.bench_subtab == BenchSubTab::Embed;
        let typing_free = !typing_in_chat && !typing_in_server && !typing_in_embed;

        if key.modifiers.contains(KeyModifiers::ALT) || typing_free {
            match key.code {
                KeyCode::Char('1') => {
                    self.view = View::Chat;
                    return;
                }
                KeyCode::Char('2') => {
                    self.view = View::Models;
                    self.refresh_models();
                    return;
                }
                KeyCode::Char('3') => {
                    self.view = View::Quantize;
                    return;
                }
                KeyCode::Char('4') => {
                    self.view = View::Server;
                    return;
                }
                KeyCode::Char('5') => {
                    self.view = View::Bench;
                    return;
                }
                KeyCode::Char('6') => {
                    self.view = View::Connect;
                    return;
                }
                KeyCode::Char('7') => {
                    self.view = View::Tune;
                    return;
                }
                KeyCode::Char('8') => {
                    self.view = View::Drafters;
                    return;
                }
                KeyCode::Char('9') => {
                    self.view = View::Download;
                    return;
                }
                KeyCode::Char('0') => {
                    self.view = View::Place;
                    return;
                }
                KeyCode::Char('?') => {
                    self.modal = Modal::Help;
                    return;
                }
                KeyCode::Char('q')
                    if typing_free && !typing_in_server && self.view != View::Models =>
                {
                    self.should_quit = true;
                    return;
                }
                _ => {}
            }
        }
        if key.code == KeyCode::F(1) {
            self.modal = Modal::Help;
            return;
        }

        match self.view {
            View::Chat => self.handle_chat_key(key),
            View::Models => self.handle_models_key(key),
            View::Quantize => self.handle_quantize_key(key),
            View::Server => self.handle_server_key(key),
            View::Bench => self.handle_bench_key(key),
            View::Connect => self.handle_connect_key(key),
            View::Tune => self.handle_tune_key(key),
            View::Drafters => self.handle_drafters_key(key),
            View::Download => self.handle_download_key(key),
            View::Place => self.handle_place_key(key),
        }
    }

    pub fn apply_place_plan_for_config(
        &mut self,
        name: String,
        cfg: &air_core::ops::forward::ForwardConfig,
        bpw: f64,
        vision_bytes: u64,
        mtp_bytes: u64,
    ) {
        let ctx = cfg.max_position_embeddings.clamp(128, 32_768);
        if self.place_plan.model_name != name {
            self.place_overrides.clear();
            self.place_idx = 0;
        }
        let mut plan = air_engine::placement::plan_placement(
            name,
            cfg,
            &self.place_hw,
            ctx,
            bpw.clamp(1.0, 16.0),
            vision_bytes,
            0,
            mtp_bytes,
        );
        plan.data_source =
            "REAL MODEL DIMS + ANALYTICAL ZIPF (skew=1.1; not live expert traces)".to_string();
        plan.apply_overrides(&self.place_overrides);
        self.place_plan = plan;
    }

    pub fn load_place_model_from_path(
        &mut self,
        path: &str,
        bpw_override: Option<f64>,
    ) -> Result<String, String> {
        let (name, cfg, est_bpw, vision_bytes, mtp_bytes) =
            air_engine::pipeline::ExecutionEngine::inspect_model_placement_inputs(path)
                .map_err(|e| e.to_string())?;
        let bpw = bpw_override.filter(|&b| b > 0.0).unwrap_or(est_bpw);
        self.apply_place_plan_for_config(name.clone(), &cfg, bpw, vision_bytes, mtp_bytes);
        Ok(name)
    }

    fn handle_place_key(&mut self, key: KeyEvent) {
        let len = self.place_plan.components.len();
        match key.code {
            KeyCode::Char('m') => {
                if self.models.is_empty() {
                    self.set_toast("No discovered models — press [o] to enter a path", true);
                    return;
                }
                let idx = (self.place_model_idx + 1) % self.models.len();
                let p = self.models[idx].path.display().to_string();
                let bpw = self.models[idx].bpw as f64;
                let arch = self.models[idx].arch.clone();
                match self.load_place_model_from_path(&p, Some(bpw)) {
                    Ok(name) => {
                        self.place_model_idx = idx;
                        self.set_toast(format!("Placement -> {name} ({arch})"), false);
                    }
                    Err(e) => self.set_toast(format!("Plan failed: {e}"), true),
                }
            }
            KeyCode::Char('o') => {
                self.modal = Modal::PlaceModel {
                    buf: self.loaded_model_path.clone().unwrap_or_default(),
                };
            }
            KeyCode::Up | KeyCode::Char('k') if len > 0 => {
                self.place_idx = self.place_idx.saturating_sub(1);
            }
            KeyCode::Down | KeyCode::Char('j') if len > 0 => {
                self.place_idx = (self.place_idx + 1).min(len - 1);
            }
            KeyCode::Right | KeyCode::Char('l') | KeyCode::Char(' ') if len > 0 => {
                let c = &mut self.place_plan.components[self.place_idx];
                c.tier = c.tier.next();
                self.place_overrides.insert(c.component.clone(), c.tier);
            }
            KeyCode::Left | KeyCode::Char('h') if len > 0 => {
                let c = &mut self.place_plan.components[self.place_idx];
                c.tier = c.tier.prev();
                self.place_overrides.insert(c.component.clone(), c.tier);
            }
            KeyCode::Char('r') => {
                self.place_overrides.clear();
                for c in &mut self.place_plan.components {
                    c.tier = c.recommended_tier;
                }
                self.set_toast("Reset all components to hardware-recommended tiers", false);
            }
            KeyCode::Char('s') => {
                let dest = air_core::home_dir()
                    .map(|h| h.join(".air-rs").join("placement.json"))
                    .unwrap_or_else(|| PathBuf::from(".air-rs/placement.json"));
                let write_res = (|| -> std::io::Result<()> {
                    if let Some(p) = dest.parent() {
                        std::fs::create_dir_all(p)?;
                    }
                    let txt = serde_json::to_string_pretty(&self.place_plan)
                        .map_err(|e| std::io::Error::other(e.to_string()))?;
                    std::fs::write(&dest, txt)
                })();
                match write_res {
                    Ok(()) => {
                        self.pending_cmds
                            .push(WorkerCmd::ApplyPlacement(self.place_plan.clone()));
                        self.set_toast(format!("Saved & applied {}", dest.display()), false);
                    }
                    Err(e) => self.set_toast(format!("Save failed: {e}"), true),
                }
            }
            _ => {}
        }
    }

    fn handle_drafters_key(&mut self, key: KeyEvent) {
        let strat_len = crate::tui::drafters::STRATEGIES.len();
        let hf_len = crate::tui::drafters::HF_DRAFTERS.len();
        match key.code {
            KeyCode::Tab => self.drafters_focus = 1 - self.drafters_focus,
            KeyCode::Up | KeyCode::Char('k') => {
                if self.drafters_focus == 0 {
                    self.drafters_strat_idx = self.drafters_strat_idx.saturating_sub(1);
                } else {
                    self.drafters_hf_idx = self.drafters_hf_idx.saturating_sub(1);
                }
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if self.drafters_focus == 0 {
                    self.drafters_strat_idx = (self.drafters_strat_idx + 1).min(strat_len - 1);
                } else {
                    self.drafters_hf_idx = (self.drafters_hf_idx + 1).min(hf_len - 1);
                }
            }
            KeyCode::Enter => {
                if self.drafters_focus == 0 {
                    let s = &crate::tui::drafters::STRATEGIES[self.drafters_strat_idx];
                    self.speculative = s.id.to_string();
                    let cp = self.drafter_checkpoints.get(s.id).cloned();
                    self.pending_cmds.push(WorkerCmd::SetDrafter {
                        strategy: s.id.to_string(),
                        checkpoint: cp,
                    });
                } else {
                    let d = &crate::tui::drafters::HF_DRAFTERS[self.drafters_hf_idx];
                    let cancel = self.mint_cancel_token();
                    self.busy_label = Some(format!("Pulling {}...", d.label));
                    self.download_progress = Some((d.repo_id.to_string(), 0, None));
                    self.pending_cmds.push(WorkerCmd::HfDownloadBundle {
                        repo_id: d.repo_id.to_string(),
                        files: vec!["model.safetensors".to_string(), "config.json".to_string()],
                        attach_to_drafter: Some(d.strategy_id.to_string()),
                        cancel,
                    });
                }
            }
            KeyCode::Char('l') => {
                self.modal = Modal::LoadDrafterCkpt { buf: String::new() };
            }
            KeyCode::Char('x') => {
                let s = &crate::tui::drafters::STRATEGIES[self.drafters_strat_idx];
                self.drafter_checkpoints.remove(s.id);
                self.set_toast(format!("Cleared checkpoint for {}", s.name), false);
            }
            _ => {}
        }
    }

    fn handle_download_key(&mut self, key: KeyEvent) {
        let len = self.dl_repos.len();
        match key.code {
            KeyCode::Char('/') => {
                self.modal = Modal::HfSearch {
                    buf: self.dl_query.clone(),
                };
            }
            KeyCode::Char('t') => {
                self.modal = Modal::HfToken { buf: String::new() };
            }
            KeyCode::Up | KeyCode::Char('k') => {
                if self.dl_repo_idx > 0 {
                    self.dl_repo_idx -= 1;
                    self.sync_selected_dl_bundle();
                }
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if len > 0 && self.dl_repo_idx + 1 < len {
                    self.dl_repo_idx += 1;
                    self.sync_selected_dl_bundle();
                }
            }
            KeyCode::Left | KeyCode::Char('h') => {
                self.dl_quant_idx = self.dl_quant_idx.saturating_sub(1);
            }
            KeyCode::Right | KeyCode::Char('l') => {
                if let Some(ref b) = self.dl_active_bundle {
                    if !b.quant_files.is_empty() {
                        self.dl_quant_idx = (self.dl_quant_idx + 1).min(b.quant_files.len() - 1);
                    }
                }
            }
            KeyCode::Char('v') => {
                if let Some(ref b) = self.dl_active_bundle {
                    if b.has_vision() {
                        self.dl_mmproj_idx = (self.dl_mmproj_idx + 1) % (b.mmproj_files.len() + 1);
                    }
                }
            }
            KeyCode::Char('m') => {
                if let Some(ref b) = self.dl_active_bundle {
                    if b.has_mtp() {
                        self.dl_include_mtp = !self.dl_include_mtp;
                    }
                }
            }
            KeyCode::Enter => {
                let bundle_dl = self.dl_active_bundle.as_ref().map(|b| {
                    (
                        b.repo_id.clone(),
                        crate::tui::downloader::selected_download_files(
                            b,
                            self.dl_quant_idx,
                            self.dl_mmproj_idx,
                            self.dl_include_mtp,
                        ),
                    )
                });
                if let Some((repo_id, files)) = bundle_dl {
                    if !files.is_empty() {
                        let cancel = self.mint_cancel_token();
                        self.busy_label = Some(format!("Downloading {repo_id}..."));
                        self.download_progress = Some((files[0].clone(), 0, None));
                        self.pending_cmds.push(WorkerCmd::HfDownloadBundle {
                            repo_id,
                            files,
                            attach_to_drafter: None,
                            cancel,
                        });
                    }
                } else if let Some(repo) = self.dl_repos.get(self.dl_repo_idx) {
                    self.pending_cmds.push(WorkerCmd::HfFetchBundle {
                        repo_id: repo.repo_id.clone(),
                    });
                }
            }
            _ => {}
        }
    }

    fn sync_selected_dl_bundle(&mut self) {
        self.dl_quant_idx = 0;
        self.dl_mmproj_idx = 0;
        self.dl_include_mtp = false;
        let Some(repo) = self.dl_repos.get(self.dl_repo_idx) else {
            self.dl_active_bundle = None;
            return;
        };
        if let Some(hit) = self
            .dl_starter_bundles
            .iter()
            .find(|b| b.repo_id == repo.repo_id)
        {
            self.dl_active_bundle = Some(hit.clone());
        } else {
            self.dl_active_bundle = None;
            self.pending_cmds.push(WorkerCmd::HfFetchBundle {
                repo_id: repo.repo_id.clone(),
            });
        }
    }

    fn handle_connect_key(&mut self, key: KeyEvent) {
        let len = crate::tui::connect::HARNESSES.len();
        let host = if self.server.host == "0.0.0.0" {
            "127.0.0.1"
        } else {
            self.server.host.as_str()
        };
        let model_id = if self.loaded_model_name == "(none)" {
            "air-model"
        } else {
            self.loaded_model_name.as_str()
        };
        match key.code {
            KeyCode::Up => {
                self.connect_idx = self.connect_idx.saturating_sub(1);
            }
            KeyCode::Char('k') => {
                self.connect_show_key = !self.connect_show_key;
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if len > 0 {
                    self.connect_idx = (self.connect_idx + 1).min(len - 1);
                }
            }
            KeyCode::Char('c') => {
                let spec = &crate::tui::connect::HARNESSES[self.connect_idx.min(len - 1)];
                let snippet = crate::tui::connect::render_harness_config(
                    spec,
                    host,
                    self.server.port,
                    model_id,
                    &self.server.api_key,
                    true,
                );
                self.pending_copy = Some(snippet);
                self.set_toast(format!("Copied {} config", spec.name), false);
            }
            KeyCode::Char('w') => {
                let spec = &crate::tui::connect::HARNESSES[self.connect_idx.min(len - 1)];
                match crate::tui::connect::write_harness_config(
                    spec,
                    host,
                    self.server.port,
                    model_id,
                    &self.server.api_key,
                ) {
                    Ok((dest, bak)) => {
                        let extra = bak.map(|_| " (backup .bak)").unwrap_or("");
                        self.set_toast(format!("Wrote {}{extra}", dest.display()), false);
                    }
                    Err(e) => self.set_toast(format!("Write failed: {e}"), true),
                }
            }
            KeyCode::Char('h') => {
                let spec = &crate::tui::connect::HARNESSES[self.connect_idx.min(len - 1)];
                self.connect_status
                    .insert(spec.id.to_string(), "Checking...".into());
                self.pending_cmds.push(WorkerCmd::ProbeHarness {
                    harness_id: spec.id.to_string(),
                    host: host.to_string(),
                    port: self.server.port,
                    model_id: model_id.to_string(),
                    api_key: self.server.api_key.clone(),
                });
            }
            _ => {}
        }
    }

    fn handle_tune_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Enter => {
                if self.tune_running || self.busy_label.is_some() {
                    return;
                }
                let cancel = self.mint_cancel_token();
                self.tune_running = true;
                self.tune_progress = Some((
                    0,
                    crate::tui::tune::TUNE_CANDIDATES.len(),
                    "Starting".into(),
                    None,
                ));
                self.busy_label = Some("Tuning...".into());
                self.pending_cmds.push(WorkerCmd::RunTune {
                    model_path: self.loaded_model_path.clone(),
                    tokens_per_run: 12,
                    cancel,
                });
            }
            KeyCode::Char('s') => {
                if self.tune_running {
                    self.request_cancel();
                    self.set_toast("Stopping tuning (nothing saved)...", false);
                }
            }
            KeyCode::Char('a') => {
                if let Some(ref rep) = self.tune_report {
                    let spec = rep.winner.speculative.clone();
                    self.speculative = spec.clone();
                    self.set_toast(
                        format!("Applied winner: {} (γ={})", spec, rep.winner.gamma),
                        false,
                    );
                    if let Some(p) = self.loaded_model_path.clone() {
                        self.request_load_model(p);
                    }
                }
            }
            _ => {}
        }
    }

    fn handle_modal_key(&mut self, key: KeyEvent) {
        if key.code == KeyCode::Esc {
            self.modal = Modal::None;
            return;
        }
        match self.modal.clone() {
            Modal::Help => {
                if matches!(key.code, KeyCode::Enter | KeyCode::Char('q' | '?')) {
                    self.modal = Modal::None;
                }
            }
            Modal::Palette {
                mut query,
                mut selected,
            } => match key.code {
                KeyCode::Up => {
                    selected = selected.saturating_sub(1);
                    self.modal = Modal::Palette { query, selected };
                }
                KeyCode::Down => {
                    let max = self.build_palette_items(&query).len().saturating_sub(1);
                    selected = (selected + 1).min(max);
                    self.modal = Modal::Palette { query, selected };
                }
                KeyCode::Backspace => {
                    query.pop();
                    self.modal = Modal::Palette { query, selected: 0 };
                }
                KeyCode::Char(c) => {
                    query.push(c);
                    self.modal = Modal::Palette { query, selected: 0 };
                }
                KeyCode::Enter => {
                    let items = self.build_palette_items(&query);
                    if let Some(it) = items.get(selected) {
                        let act = it.action.clone();
                        self.modal = Modal::None;
                        self.apply_palette_action(act);
                    } else {
                        self.modal = Modal::None;
                    }
                }
                _ => {}
            },
            Modal::SystemPrompt { mut buf } => match key.code {
                KeyCode::Enter => {
                    self.system_prompt = buf;
                    self.modal = Modal::None;
                    self.set_toast("System prompt updated", false);
                }
                KeyCode::Backspace => {
                    buf.pop();
                    self.modal = Modal::SystemPrompt { buf };
                }
                KeyCode::Char(c) => {
                    buf.push(c);
                    self.modal = Modal::SystemPrompt { buf };
                }
                _ => {}
            },
            Modal::JsonSchema { mut buf } => match key.code {
                KeyCode::Enter => {
                    let t = buf.trim().to_string();
                    self.json_schema = if t.is_empty() { None } else { Some(t) };
                    self.modal = Modal::None;
                    self.set_toast("JSON schema constraint updated", false);
                }
                KeyCode::Backspace => {
                    buf.pop();
                    self.modal = Modal::JsonSchema { buf };
                }
                KeyCode::Char(c) => {
                    buf.push(c);
                    self.modal = Modal::JsonSchema { buf };
                }
                _ => {}
            },
            Modal::AddDir { mut buf } => match key.code {
                KeyCode::Enter => {
                    let p = PathBuf::from(buf.trim());
                    if p.exists() {
                        self.extra_roots.push(p);
                        self.refresh_models();
                        self.set_toast("Added scan directory", false);
                    } else {
                        self.set_toast("Directory does not exist", true);
                    }
                    self.modal = Modal::None;
                }
                KeyCode::Backspace => {
                    buf.pop();
                    self.modal = Modal::AddDir { buf };
                }
                KeyCode::Char(c) => {
                    buf.push(c);
                    self.modal = Modal::AddDir { buf };
                }
                _ => {}
            },
            Modal::PullModel { mut buf } => match key.code {
                KeyCode::Enter => {
                    let spec = buf.trim().to_string();
                    self.modal = Modal::None;
                    if !spec.is_empty() {
                        let cancel = self.mint_cancel_token();
                        self.busy_label = Some(format!("Pulling {spec}..."));
                        self.pull_progress = Some((spec.clone(), 0, None));
                        self.pending_cmds
                            .push(WorkerCmd::PullModel { spec, cancel });
                    }
                }
                KeyCode::Backspace => {
                    buf.pop();
                    self.modal = Modal::PullModel { buf };
                }
                KeyCode::Char(c) => {
                    buf.push(c);
                    self.modal = Modal::PullModel { buf };
                }
                _ => {}
            },
            Modal::AttachFile { mut buf } => match key.code {
                KeyCode::Enter => {
                    let p = buf.trim().to_string();
                    self.modal = Modal::None;
                    if !p.is_empty() {
                        self.attachments.push(p.clone());
                        self.set_toast(format!("Attached {p}"), false);
                    }
                }
                KeyCode::Backspace => {
                    buf.pop();
                    self.modal = Modal::AttachFile { buf };
                }
                KeyCode::Char(c) => {
                    buf.push(c);
                    self.modal = Modal::AttachFile { buf };
                }
                _ => {}
            },
            Modal::HfSearch { mut buf } => match key.code {
                KeyCode::Enter => {
                    let q = buf.trim().to_string();
                    self.modal = Modal::None;
                    if !q.is_empty() {
                        self.dl_query = q.clone();
                        self.dl_searching = true;
                        self.busy_label = Some(format!("Searching HF: {q}..."));
                        self.pending_cmds.push(WorkerCmd::HfSearch { query: q });
                    }
                }
                KeyCode::Backspace => {
                    buf.pop();
                    self.modal = Modal::HfSearch { buf };
                }
                KeyCode::Char(c) => {
                    buf.push(c);
                    self.modal = Modal::HfSearch { buf };
                }
                _ => {}
            },
            Modal::LoadDrafterCkpt { mut buf } => match key.code {
                KeyCode::Enter => {
                    let cp = buf.trim().to_string();
                    self.modal = Modal::None;
                    if !cp.is_empty() {
                        let s = &crate::tui::drafters::STRATEGIES[self.drafters_strat_idx];
                        self.drafter_checkpoints
                            .insert(s.id.to_string(), cp.clone());
                        self.speculative = s.id.to_string();
                        self.pending_cmds.push(WorkerCmd::SetDrafter {
                            strategy: s.id.to_string(),
                            checkpoint: Some(cp),
                        });
                    }
                }
                KeyCode::Backspace => {
                    buf.pop();
                    self.modal = Modal::LoadDrafterCkpt { buf };
                }
                KeyCode::Char(c) => {
                    buf.push(c);
                    self.modal = Modal::LoadDrafterCkpt { buf };
                }
                _ => {}
            },
            Modal::PlaceModel { mut buf } => match key.code {
                KeyCode::Enter => {
                    let p = buf.trim().to_string();
                    self.modal = Modal::None;
                    if !p.is_empty() {
                        match self.load_place_model_from_path(&p, None) {
                            Ok(name) => self.set_toast(format!("Placement -> {name}"), false),
                            Err(e) => self.set_toast(format!("Plan failed: {e}"), true),
                        }
                    }
                }
                KeyCode::Backspace => {
                    buf.pop();
                    self.modal = Modal::PlaceModel { buf };
                }
                KeyCode::Char(c) => {
                    buf.push(c);
                    self.modal = Modal::PlaceModel { buf };
                }
                _ => {}
            },
            Modal::HfToken { mut buf } => match key.code {
                KeyCode::Enter => {
                    let tok = buf.trim().to_string();
                    self.modal = Modal::None;
                    if !tok.is_empty() {
                        match air_core::model::hub::save_hf_token(&tok) {
                            Ok(path) => {
                                self.hf_token_masked =
                                    Some(air_core::model::hub::mask_hf_token(&tok));
                                self.set_toast(
                                    format!("Saved HF token (0600) to {}", path.display()),
                                    false,
                                );
                            }
                            Err(e) => self.set_toast(format!("Token save failed: {e}"), true),
                        }
                    }
                }
                KeyCode::Backspace => {
                    buf.pop();
                    self.modal = Modal::HfToken { buf };
                }
                KeyCode::Char(c) => {
                    buf.push(c);
                    self.modal = Modal::HfToken { buf };
                }
                _ => {}
            },
            Modal::ConfirmDelete { idx } => match key.code {
                KeyCode::Char('y' | 'Y') => {
                    if let Some(m) = self.models.get(idx) {
                        let deleted_path = m.path.display().to_string();
                        let res = if m.path.is_dir() {
                            std::fs::remove_dir_all(&m.path)
                        } else {
                            std::fs::remove_file(&m.path)
                        };
                        match res {
                            Ok(()) => {
                                if self.loaded_model_path.as_deref() == Some(deleted_path.as_str())
                                {
                                    self.loaded_model_path = None;
                                    self.loaded_model_name = "(none)".into();
                                    self.loaded_arch = "-".into();
                                    self.loaded_quant = "-".into();
                                }
                                if self.server.model_path == deleted_path {
                                    self.server.model_path.clear();
                                }
                                self.set_toast(format!("Deleted {}", m.name), false);
                                self.refresh_models();
                            }
                            Err(e) => self.set_toast(format!("Delete failed: {e}"), true),
                        }
                    }
                    self.modal = Modal::None;
                }
                KeyCode::Char('n' | 'N') => self.modal = Modal::None,
                _ => {}
            },
            Modal::None => {}
        }
    }

    fn apply_palette_action(&mut self, action: PaletteAction) {
        match action {
            PaletteAction::SwitchView(v) => {
                self.view = v;
                if v == View::Models {
                    self.refresh_models();
                }
            }
            PaletteAction::LoadModel(p) => {
                self.request_load_model(p);
                self.view = View::Chat;
            }
            PaletteAction::SelectBackend(b) => {
                self.backend = b.to_string();
                self.set_toast(format!("Backend set to {b}"), false);
            }
            PaletteAction::SelectSpec(s) => {
                self.speculative = s.to_string();
                self.set_toast(format!("Speculative strategy: {s}"), false);
                if let Some(p) = self.loaded_model_path.clone() {
                    self.request_load_model(p);
                }
            }
            PaletteAction::SelectQuant(f) => {
                self.quant_format = f;
                self.view = View::Quantize;
            }
            PaletteAction::ResetChat => {
                self.messages.clear();
                self.attachments.clear();
                self.set_toast("Conversation cleared", false);
            }
            PaletteAction::OpenHelp => self.modal = Modal::Help,
            PaletteAction::Quit => self.should_quit = true,
        }
    }

    fn handle_chat_key(&mut self, key: KeyEvent) {
        if key.code == KeyCode::Tab {
            self.chat_sidebar_focus = !self.chat_sidebar_focus;
            return;
        }
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('r') => {
                    self.messages.clear();
                    self.attachments.clear();
                    self.set_toast("Conversation reset", false);
                    return;
                }
                KeyCode::Char('a') => {
                    self.modal = Modal::AttachFile { buf: String::new() };
                    return;
                }
                KeyCode::Char('j') => {
                    self.input.push('\n');
                    return;
                }
                KeyCode::Char('e') => {
                    if let Some(pos) = self.messages.iter().rposition(|m| m.role == "user") {
                        self.input = self.messages[pos].content.clone();
                        self.messages.truncate(pos);
                    }
                    return;
                }
                _ => {}
            }
        }
        if self.chat_sidebar_focus {
            match key.code {
                KeyCode::Left => self.temperature = (self.temperature - 0.1).max(0.0),
                KeyCode::Right => self.temperature = (self.temperature + 0.1).min(2.0),
                KeyCode::Up => self.max_tokens = self.max_tokens.saturating_add(32).min(4096),
                KeyCode::Down => self.max_tokens = self.max_tokens.saturating_sub(32).max(16),
                KeyCode::Char('j') => {
                    self.modal = Modal::JsonSchema {
                        buf: self.json_schema.clone().unwrap_or_default(),
                    };
                }
                KeyCode::Char('e') => {
                    self.modal = Modal::SystemPrompt {
                        buf: self.system_prompt.clone(),
                    };
                }
                KeyCode::Char('y') => {
                    if let Some(last) = self.messages.iter().rev().find(|m| m.role == "assistant") {
                        self.pending_copy = Some(last.content.clone());
                        self.set_toast("Copied reply via OSC 52", false);
                    }
                }
                KeyCode::Esc => self.chat_sidebar_focus = false,
                _ => {}
            }
            return;
        }
        match key.code {
            KeyCode::Enter => self.submit_chat(),
            KeyCode::Backspace => {
                self.input.pop();
            }
            KeyCode::PageUp => self.chat_scroll = self.chat_scroll.saturating_add(5),
            KeyCode::PageDown => self.chat_scroll = self.chat_scroll.saturating_sub(5),
            KeyCode::Char(c) => self.input.push(c),
            _ => {}
        }
    }

    pub fn submit_chat(&mut self) {
        let trimmed = self.input.trim().to_string();
        if trimmed.is_empty() || self.streaming {
            return;
        }
        if trimmed.starts_with('/') {
            self.input.clear();
            self.handle_slash_command(&trimmed);
            return;
        }
        if self.busy_label.is_some() {
            self.set_toast("Wait for active job or press Ctrl+S to cancel", true);
            return;
        }
        if self.loaded_model_path.is_none() {
            if let Some(first) = self.models.first() {
                let p = first.path.display().to_string();
                self.set_toast(
                    format!("Loading {} — press Enter again once ready", first.name),
                    false,
                );
                self.request_load_model(p);
            } else {
                self.set_toast("No model loaded. Open [2] Models or Ctrl+P.", true);
            }
            return;
        }
        self.input.clear();
        self.messages.push(ChatEntry {
            role: "user".to_string(),
            content: trimmed,
            meta: None,
        });
        self.messages.push(ChatEntry {
            role: "assistant".to_string(),
            content: String::new(),
            meta: Some("streaming...".to_string()),
        });
        self.chat_scroll = 0;
        self.streaming = true;
        let cancel = self.mint_cancel_token();
        let history: Vec<(String, String)> = self
            .messages
            .iter()
            .filter(|m| m.role == "user" || m.role == "assistant")
            .filter(|m| !m.content.is_empty())
            .map(|m| (m.role.clone(), m.content.clone()))
            .collect();
        let attachments = std::mem::take(&mut self.attachments);
        self.pending_cmds.push(WorkerCmd::Generate {
            chat_model_type: self.loaded_arch.clone(),
            messages: history,
            system_prompt: self.system_prompt.clone(),
            attachments,
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            max_tokens: self.max_tokens,
            json_schema: self.json_schema.clone(),
            cancel,
        });
    }

    fn handle_slash_command(&mut self, cmd: &str) {
        let mut parts = cmd.splitn(2, ' ');
        let head = parts.next().unwrap_or("");
        let arg = parts.next().unwrap_or("").trim();
        match head {
            "/help" => self.modal = Modal::Help,
            "/quit" | "/exit" => self.should_quit = true,
            "/reset" => {
                self.messages.clear();
                self.attachments.clear();
                self.set_toast("Conversation cleared", false);
            }
            "/model" if !arg.is_empty() => self.request_load_model(arg.to_string()),
            "/model" => self.view = View::Models,
            "/system" => {
                if arg.is_empty() {
                    self.modal = Modal::SystemPrompt {
                        buf: self.system_prompt.clone(),
                    };
                } else {
                    self.system_prompt = arg.to_string();
                    self.set_toast("System prompt updated", false);
                }
            }
            "/temp" => match arg.parse::<f32>() {
                Ok(t) if t.is_finite() => {
                    self.temperature = t.clamp(0.0, 2.0);
                    self.set_toast(format!("Temperature = {:.2}", self.temperature), false);
                }
                _ => self.set_toast("Usage: /temp <0.0..2.0>", true),
            },
            "/spec" if !arg.is_empty() => {
                self.speculative = arg.to_string();
                self.set_toast(format!("Speculative = {arg}"), false);
                if let Some(p) = self.loaded_model_path.clone() {
                    self.request_load_model(p);
                }
            }
            "/serve" => {
                if self.server.model_path.trim().is_empty() {
                    if let Some(p) = self.loaded_model_path.clone() {
                        self.server.model_path = p;
                    }
                }
                self.view = View::Server;
                self.toggle_server();
            }
            "/schema" => {
                self.modal = Modal::JsonSchema {
                    buf: if arg.is_empty() {
                        self.json_schema.clone().unwrap_or_default()
                    } else {
                        arg.to_string()
                    },
                };
            }
            "/copy" => {
                if let Some(last) = self.messages.iter().rev().find(|m| m.role == "assistant") {
                    self.pending_copy = Some(last.content.clone());
                    self.set_toast("Copied last reply via OSC 52", false);
                }
            }
            "/save" => {
                let path = if arg.is_empty() {
                    "air_chat_export.md"
                } else {
                    arg
                };
                let mut md = String::new();
                for m in &self.messages {
                    md.push_str(&format!("### {}\n{}\n\n", m.role, m.content));
                }
                match std::fs::write(path, md) {
                    Ok(()) => self.set_toast(format!("Saved to {path}"), false),
                    Err(e) => self.set_toast(format!("Save failed: {e}"), true),
                }
            }
            _ => self.set_toast(format!("Unknown command '{head}' (try /help)"), true),
        }
    }

    fn handle_models_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Up | KeyCode::Char('k') => {
                self.selected_model_idx = self.selected_model_idx.saturating_sub(1);
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if !self.models.is_empty() {
                    self.selected_model_idx =
                        (self.selected_model_idx + 1).min(self.models.len() - 1);
                }
            }
            KeyCode::Char('r') => {
                self.refresh_models();
                self.set_toast("Models refreshed", false);
            }
            KeyCode::Char('+') => self.modal = Modal::AddDir { buf: String::new() },
            KeyCode::Char('p') => self.modal = Modal::PullModel { buf: String::new() },
            KeyCode::Enter => {
                if let Some(m) = self.models.get(self.selected_model_idx) {
                    let p = m.path.display().to_string();
                    self.request_load_model(p);
                    self.view = View::Chat;
                }
            }
            KeyCode::Char('q') => {
                if self.models.get(self.selected_model_idx).is_some() {
                    self.quant_source_idx = self.selected_model_idx;
                    self.update_quant_output_preview();
                    self.view = View::Quantize;
                }
            }
            KeyCode::Char('s') => {
                if let Some(m) = self.models.get(self.selected_model_idx) {
                    let p = m.path.display().to_string();
                    self.server.model_path = p.clone();
                    if p.ends_with(".uqe.json") {
                        self.set_toast("Note: Serve needs SafeTensors dir or .gguf", true);
                    }
                    self.view = View::Server;
                }
            }
            KeyCode::Char('e') => {
                if let Some(m) = self.models.get(self.selected_model_idx) {
                    self.request_load_model(m.path.display().to_string());
                    self.bench_subtab = BenchSubTab::Perplexity;
                    self.view = View::Bench;
                }
            }
            KeyCode::Char('d') if !self.models.is_empty() => {
                self.modal = Modal::ConfirmDelete {
                    idx: self.selected_model_idx,
                };
            }
            _ => {}
        }
    }

    fn handle_quantize_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Up | KeyCode::Char('k') => {
                self.quant_source_idx = self.quant_source_idx.saturating_sub(1);
                self.update_quant_output_preview();
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if !self.models.is_empty() {
                    self.quant_source_idx = (self.quant_source_idx + 1).min(self.models.len() - 1);
                    self.update_quant_output_preview();
                }
            }
            KeyCode::Left | KeyCode::Char('h') => {
                let all = air_uqe::QUANT_FORMATS;
                let idx = all
                    .iter()
                    .position(|f| f.name == self.quant_format.cli_name())
                    .unwrap_or(0);
                self.quant_format = QuantFormat(&all[(idx + all.len() - 1) % all.len()]);
                self.update_quant_output_preview();
            }
            KeyCode::Right | KeyCode::Char('l') | KeyCode::Tab => {
                let all = air_uqe::QUANT_FORMATS;
                let idx = all
                    .iter()
                    .position(|f| f.name == self.quant_format.cli_name())
                    .unwrap_or(0);
                self.quant_format = QuantFormat(&all[(idx + 1) % all.len()]);
                self.update_quant_output_preview();
            }
            KeyCode::Char('[') => {
                let fams = air_uqe::ALL_FAMILIES;
                let fi = fams
                    .iter()
                    .position(|&fm| fm == self.quant_format.family())
                    .unwrap_or(0);
                let prev_fam = fams[(fi + fams.len() - 1) % fams.len()];
                if let Some(first) = air_uqe::formats_in_family(prev_fam).first() {
                    self.quant_format = QuantFormat(first);
                    self.update_quant_output_preview();
                }
            }
            KeyCode::Char(']') => {
                let fams = air_uqe::ALL_FAMILIES;
                let fi = fams
                    .iter()
                    .position(|&fm| fm == self.quant_format.family())
                    .unwrap_or(0);
                let next_fam = fams[(fi + 1) % fams.len()];
                if let Some(first) = air_uqe::formats_in_family(next_fam).first() {
                    self.quant_format = QuantFormat(first);
                    self.update_quant_output_preview();
                }
            }
            KeyCode::Enter => {
                if self.busy_label.is_some() {
                    return;
                }
                if let Some(src) = self.models.get(self.quant_source_idx) {
                    let src_str = src.path.display().to_string();
                    if src_str.ends_with(".uqe.json") {
                        self.set_toast(
                            "Cannot re-quantize .uqe.json; select SafeTensors or .gguf",
                            true,
                        );
                        return;
                    }
                    let output = format!(
                        "models/{}_{}.bin",
                        src.name.replace(' ', "_"),
                        self.quant_format.cli_name()
                    );
                    self.quant_output = output.clone();
                    let cancel = self.mint_cancel_token();
                    self.busy_label =
                        Some(format!("Quantizing ({})...", self.quant_format.cli_name()));
                    self.pending_cmds.push(WorkerCmd::Quantize {
                        input: src_str,
                        output,
                        format: self.quant_format,
                        cancel,
                    });
                }
            }
            KeyCode::Char('c') => {
                if let Some(manifest) = self.quant_last_manifest.clone() {
                    self.request_load_model(manifest);
                    self.view = View::Chat;
                }
            }
            KeyCode::Char('e') => {
                if let Some(manifest) = self.quant_last_manifest.clone() {
                    self.request_load_model(manifest);
                    self.bench_subtab = BenchSubTab::Perplexity;
                    self.view = View::Bench;
                }
            }
            _ => {}
        }
    }

    fn handle_server_key(&mut self, key: KeyEvent) {
        if key.code == KeyCode::Tab {
            self.server.active_field = (self.server.active_field + 1) % ServerForm::FIELD_COUNT;
            return;
        }
        if key.code == KeyCode::BackTab {
            self.server.active_field =
                (self.server.active_field + ServerForm::FIELD_COUNT - 1) % ServerForm::FIELD_COUNT;
            return;
        }
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('t') => {
                    self.server.snippet_tab = self.server.snippet_tab.next();
                    return;
                }
                KeyCode::Char('y') => {
                    self.pending_copy = Some(self.server.active_snippet());
                    self.set_toast("Copied client snippet via OSC 52", false);
                    return;
                }
                KeyCode::Char('x') => {
                    self.server.mask_key = !self.server.mask_key;
                    return;
                }
                KeyCode::Char(' ') => {
                    self.toggle_server();
                    return;
                }
                _ => {}
            }
        }
        if key.code == KeyCode::Enter {
            self.toggle_server();
            return;
        }
        if key.code == KeyCode::Esc {
            self.view = View::Models;
            return;
        }
        let field = self.server.active_field;
        match key.code {
            KeyCode::Backspace => match field {
                0 => {
                    self.server.host.pop();
                }
                1 => {
                    let s = self.server.port.to_string();
                    let trimmed = &s[..s.len().saturating_sub(1)];
                    self.server.port = trimmed.parse().unwrap_or(0);
                }
                2 => {
                    self.server.model_path.pop();
                }
                3 => {
                    self.server.tls_cert.pop();
                }
                4 => {
                    self.server.tls_key.pop();
                }
                5 => {
                    self.server.api_key.pop();
                }
                6 => {
                    self.server.rate_limit_rpm.pop();
                }
                _ => {}
            },
            KeyCode::Char(c) => match field {
                0 => self.server.host.push(c),
                1 if c.is_ascii_digit() => {
                    let s = format!("{}{c}", self.server.port);
                    if let Ok(p) = s.parse::<u16>() {
                        self.server.port = p;
                    }
                }
                2 => self.server.model_path.push(c),
                3 => self.server.tls_cert.push(c),
                4 => self.server.tls_key.push(c),
                5 => self.server.api_key.push(c),
                6 if c.is_ascii_digit() => self.server.rate_limit_rpm.push(c),
                _ => {}
            },
            _ => {}
        }
    }

    pub fn toggle_server(&mut self) {
        if self.server.running {
            self.pending_cmds.push(WorkerCmd::StopServer);
            return;
        }
        let api_keys = if self.server.api_key.trim().is_empty() {
            Vec::new()
        } else {
            self.server
                .api_key
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        };
        let opt = |s: &str| {
            let t = s.trim();
            (!t.is_empty()).then(|| t.to_string())
        };
        let rpm = self.server.rate_limit_rpm.trim().parse::<u32>().ok();
        self.pending_cmds.push(WorkerCmd::StartServer {
            host: self.server.host.clone(),
            port: self.server.port,
            model_path: opt(&self.server.model_path),
            tls_cert: opt(&self.server.tls_cert),
            tls_key: opt(&self.server.tls_key),
            api_keys,
            rate_limit_rpm: rpm,
        });
    }

    fn handle_bench_key(&mut self, key: KeyEvent) {
        let in_embed = self.bench_subtab == BenchSubTab::Embed;
        match key.code {
            KeyCode::Left => self.bench_subtab = self.bench_subtab.prev(),
            KeyCode::Right => self.bench_subtab = self.bench_subtab.next(),
            KeyCode::Char('h') if !in_embed => self.bench_subtab = self.bench_subtab.prev(),
            KeyCode::Char('l') if !in_embed => self.bench_subtab = self.bench_subtab.next(),
            KeyCode::Tab => self.embed_focus = (self.embed_focus + 1) % 2,
            KeyCode::Char('l') if in_embed && key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.embed_pooling = match self.embed_pooling.as_str() {
                    "mean" => "cls",
                    "cls" => "last",
                    _ => "mean",
                }
                .to_string();
            }
            KeyCode::Char('n') if in_embed && key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.embed_normalize = !self.embed_normalize;
            }
            KeyCode::Enter => match self.bench_subtab {
                BenchSubTab::Bench => {
                    self.busy_label = Some("Running benchmark...".into());
                    self.pending_cmds.push(WorkerCmd::RunBench {
                        model: self.loaded_model_path.clone(),
                        iterations: self.bench_iterations,
                    });
                }
                BenchSubTab::Perplexity => {
                    let Some(model) = self.loaded_model_path.clone() else {
                        self.set_toast("Load a model first in [2] Models", true);
                        return;
                    };
                    if self.ppl_file.is_empty() {
                        self.set_toast("No perplexity file configured", true);
                        return;
                    }
                    self.ppl_curve.clear();
                    let cancel = self.mint_cancel_token();
                    self.busy_label = Some("Evaluating perplexity...".into());
                    self.pending_cmds.push(WorkerCmd::EvalPerplexity {
                        model,
                        file: self.ppl_file.clone(),
                        context: self.ppl_context,
                        chunks: self.ppl_chunks,
                        cancel,
                    });
                }
                BenchSubTab::Embed => {
                    let Some(model) = self.loaded_model_path.clone() else {
                        self.set_toast("Load a model first in [2] Models", true);
                        return;
                    };
                    self.busy_label = Some("Computing embeddings...".into());
                    self.pending_cmds.push(WorkerCmd::RunEmbed {
                        model,
                        text_a: self.embed_text_a.clone(),
                        text_b: self.embed_text_b.clone(),
                        pooling: self.embed_pooling.clone(),
                        normalize: self.embed_normalize,
                    });
                }
            },
            KeyCode::Char('+') if self.bench_subtab == BenchSubTab::Bench => {
                self.bench_iterations = (self.bench_iterations + 10).min(500);
            }
            KeyCode::Char('-') if self.bench_subtab == BenchSubTab::Bench => {
                self.bench_iterations = self.bench_iterations.saturating_sub(10).max(5);
            }
            KeyCode::Backspace if in_embed => {
                if self.embed_focus == 0 {
                    self.embed_text_a.pop();
                } else {
                    self.embed_text_b.pop();
                }
            }
            KeyCode::Char(c) if in_embed && !key.modifiers.contains(KeyModifiers::CONTROL) => {
                if self.embed_focus == 0 {
                    self.embed_text_a.push(c);
                } else {
                    self.embed_text_b.push(c);
                }
            }
            _ => {}
        }
    }

    pub fn apply_event(&mut self, ev: WorkerEvent) {
        match ev {
            WorkerEvent::ModelLoaded {
                path,
                name,
                arch,
                vocab_size,
                hidden_size,
                speculative,
                has_tokenizer,
                config,
            } => {
                self.loaded_model_path = Some(path.clone());
                self.loaded_model_name = name.clone();
                self.loaded_arch = arch.clone();
                self.loaded_vocab = vocab_size;
                self.loaded_hidden = hidden_size;
                self.speculative = speculative;
                self.loaded_has_tokenizer = has_tokenizer;
                let entry_match = self
                    .models
                    .iter()
                    .enumerate()
                    .find(|(_, m)| m.path.display().to_string() == path);
                let (bpw, quant_lbl) = if let Some((idx, m)) = entry_match {
                    self.place_model_idx = idx;
                    (m.bpw as f64, format!("{} {:.2}bpw", m.format_label, m.bpw))
                } else {
                    (4.5, "auto".into())
                };
                self.loaded_quant = quant_lbl;
                let (vision_bytes, mtp_bytes) =
                    air_engine::pipeline::ExecutionEngine::inspect_model_placement_inputs(&path)
                        .map(|(_, _, _, v, m)| (v, m))
                        .unwrap_or((0, 0));
                self.apply_place_plan_for_config(
                    name.clone(),
                    &config,
                    bpw,
                    vision_bytes,
                    mtp_bytes,
                );
                self.server.model_path = path;
                self.busy_label = None;
                self.set_toast(format!("Loaded {name} ({arch})"), false);
            }
            WorkerEvent::Token { text, tok_per_sec } => {
                if let Some(last) = self.messages.last_mut().filter(|m| m.role == "assistant") {
                    last.content.push_str(&text);
                }
                self.last_tps = tok_per_sec;
                self.tps_history.push_back((tok_per_sec * 10.0) as u64);
                while self.tps_history.len() > 24 {
                    self.tps_history.pop_front();
                }
            }
            WorkerEvent::GenerationDone {
                tokens,
                elapsed_secs,
                tok_per_sec,
                cancelled,
            } => {
                self.streaming = false;
                self.last_tps = tok_per_sec;
                if let Some(last) = self.messages.last_mut().filter(|m| m.role == "assistant") {
                    let tag = if cancelled { "stopped" } else { "done" };
                    last.meta = Some(format!(
                        "{tok_per_sec:.1} tok/s · {tokens} tok · {elapsed_secs:.2}s · {tag}"
                    ));
                }
            }
            WorkerEvent::PullProgress {
                spec,
                downloaded,
                total,
            } => {
                self.pull_progress = Some((spec, downloaded, total));
            }
            WorkerEvent::PullDone { spec, path } => {
                self.pull_progress = None;
                self.busy_label = None;
                self.refresh_models();
                self.set_toast(format!("Pulled {spec} -> {path}"), false);
            }
            WorkerEvent::QuantProgress {
                tensor,
                index,
                total,
            } => {
                self.quant_progress = Some((tensor, index, total));
            }
            WorkerEvent::QuantDone {
                output,
                manifest,
                bytes,
                tensors,
            } => {
                self.quant_progress = None;
                self.busy_label = None;
                self.quant_last_manifest = Some(manifest.clone());
                self.quant_last_summary = Some(format!(
                    "{tensors} tensors · {} -> {output}",
                    format_bytes(bytes as u64)
                ));
                self.refresh_models();
                self.set_toast(format!("Quantized -> {manifest}"), false);
            }
            WorkerEvent::BenchDone(res) => {
                self.busy_label = None;
                self.bench_prev = self.bench_last.take();
                let tps = res.tok_per_sec;
                self.bench_last = Some(res);
                self.set_toast(format!("Bench done: {tps:.1} tok/s"), false);
            }
            WorkerEvent::PplProgress { chunk, total, ppl } => {
                self.ppl_progress = Some((chunk, total));
                self.ppl_last = Some(ppl);
                self.ppl_curve.push_back((ppl * 100.0) as u64);
                while self.ppl_curve.len() > 32 {
                    self.ppl_curve.pop_front();
                }
            }
            WorkerEvent::PplDone { chunks, ppl } => {
                self.busy_label = None;
                self.ppl_progress = None;
                self.ppl_last = Some(ppl);
                self.set_toast(format!("Perplexity ({chunks} chunks): {ppl:.4}"), false);
            }
            WorkerEvent::EmbedDone {
                dim,
                norm_a,
                norm_b,
                cosine,
            } => {
                self.busy_label = None;
                self.embed_last = Some((dim, norm_a, norm_b, cosine));
                self.set_toast(format!("Embed cosine = {cosine:.4}"), false);
            }
            WorkerEvent::ServerStarted { bound_addr } => {
                self.server.running = true;
                self.server.bound_addr = Some(bound_addr.clone());
                self.set_toast(format!("Server live on {bound_addr}"), false);
            }
            WorkerEvent::ServerStopped => {
                self.server.running = false;
                self.server.bound_addr = None;
                self.set_toast("Server stopped", false);
            }
            WorkerEvent::ServerLog(row) => {
                self.server.logs.push_front(row);
                while self.server.logs.len() > 200 {
                    self.server.logs.pop_back();
                }
            }
            WorkerEvent::HarnessProbed { harness_id, status } => {
                self.connect_status.insert(harness_id, status);
            }
            WorkerEvent::TuneProgress {
                idx,
                total,
                label,
                eta_secs,
            } => {
                self.tune_progress = Some((idx, total, label, eta_secs));
            }
            WorkerEvent::TuneDone(report) => {
                self.tune_running = false;
                self.busy_label = None;
                self.tune_progress = None;
                if let Some(rep) = report {
                    let msg = format!(
                        "Tuned: {} ({:.1} tok/s)",
                        rep.winner.label, rep.winner.tok_per_sec
                    );
                    self.tune_report = Some(rep);
                    self.set_toast(msg, false);
                } else {
                    self.set_toast("Tuning stopped — saved settings unchanged", false);
                }
            }
            WorkerEvent::DrafterSwapped {
                strategy,
                has_weights,
                checkpoint,
            } => {
                let w_lbl = if has_weights {
                    "real weights"
                } else {
                    "default head"
                };
                let extra = checkpoint
                    .as_deref()
                    .map(|p| format!(" [{p}]"))
                    .unwrap_or_default();
                self.set_toast(format!("Drafter -> {strategy} ({w_lbl}){extra}"), false);
            }
            WorkerEvent::RuntimeStats(stats) => {
                if stats.live_expert_total_calls > 0 {
                    let mode = if stats.expert_split_is_live {
                        "real VRAM/CPU split"
                    } else {
                        "est. VRAM/CPU split"
                    };
                    self.place_plan.data_source = format!(
                        "LIVE EXPERT TRACE ({} routed calls · {mode})",
                        stats.live_expert_total_calls
                    );
                }
                self.runtime_stats = stats;
            }
            WorkerEvent::HfSearchDone { query, repos } => {
                self.dl_searching = false;
                self.busy_label = None;
                self.dl_query = query;
                self.dl_repos = repos;
                self.dl_repo_idx = 0;
                self.sync_selected_dl_bundle();
            }
            WorkerEvent::HfBundleReady(bundle) => {
                self.dl_active_bundle = Some(bundle);
                self.dl_quant_idx = 0;
                self.dl_mmproj_idx = 0;
                self.dl_include_mtp = false;
            }
            WorkerEvent::HfDownloadProgress {
                file,
                downloaded,
                total,
            } => {
                self.download_progress = Some((file, downloaded, total));
            }
            WorkerEvent::HfDownloadDone {
                repo_id,
                dir,
                attach_to_drafter,
            } => {
                self.busy_label = None;
                self.download_progress = None;
                if let Some(strat_id) = attach_to_drafter {
                    self.drafter_checkpoints
                        .insert(strat_id.clone(), dir.clone());
                    self.speculative = strat_id.clone();
                    self.pending_cmds.push(WorkerCmd::SetDrafter {
                        strategy: strat_id,
                        checkpoint: Some(dir),
                    });
                    self.set_toast(format!("Downloaded & attached drafter {repo_id}"), false);
                } else {
                    self.refresh_models();
                    self.set_toast(format!("Downloaded {repo_id} -> {dir}"), false);
                }
            }
            WorkerEvent::Error { context, message } => {
                if context == "Tune" {
                    self.tune_running = false;
                    self.tune_progress = None;
                }
                if context == "HF Search" {
                    self.dl_searching = false;
                }
                if context == "Download" {
                    self.download_progress = None;
                }
                if context == "Server" {
                    self.server.running = false;
                    self.server.bound_addr = None;
                }
                if self.streaming {
                    if let Some(last) = self.messages.last_mut().filter(|m| m.role == "assistant") {
                        last.meta = Some("error".to_string());
                    }
                }
                self.streaming = false;
                self.busy_label = None;
                self.pull_progress = None;
                self.quant_progress = None;
                self.ppl_progress = None;
                self.set_toast(format!("{context}: {message}"), true);
            }
        }
    }
}
