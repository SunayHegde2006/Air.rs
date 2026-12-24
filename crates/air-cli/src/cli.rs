use clap::{Parser, Subcommand};

#[derive(Parser, Debug)]
#[command(
    name = "air-rs",
    version = env!("CARGO_PKG_VERSION"),
    about = "Zero-config hardware-native LLM inference engine"
)]
pub struct Cli {
    /// Disable interactive TUI launch when running with no subcommand
    #[arg(long, global = true)]
    pub no_tui: bool,

    #[command(subcommand)]
    pub command: Option<Commands>,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Launch the unified Air.rs terminal UI (default when no subcommand on a TTY)
    Tui {
        /// Optional initial model path to load into Chat
        #[arg(short, long)]
        model: Option<String>,
    },

    /// Run inference interactive chat or completion
    Run {
        /// Model path (directory with safetensors/config.json, .gguf, or HuggingFace spec)
        #[arg(required = true)]
        model: String,

        /// Optional prompt string
        #[arg(short, long)]
        prompt: Option<String>,

        /// System prompt
        #[arg(long)]
        system: Option<String>,

        /// Sampling temperature
        #[arg(short, long, default_value_t = 0.7)]
        temperature: f32,

        /// Top-k filtering threshold
        #[arg(long, default_value_t = 40)]
        top_k: usize,

        /// Top-p nucleus probability threshold
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,

        /// Maximum tokens to generate
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,

        /// Optional JSON schema constraint for structured output
        #[arg(long)]
        json_schema: Option<String>,

        /// Backend hardware selection (auto, cuda, rocm, metal, wgpu, cpu)
        #[arg(short, long, default_value = "auto")]
        backend: String,

        /// Speculative strategy (auto, eagle, eagle3, dspark, dflash, dflash2, mtp, medusa, lookahead, ngram)
        #[arg(long, default_value = "auto")]
        speculative: String,

        /// Optional SafeTensors draft checkpoint path/directory for speculative decoding
        #[arg(long)]
        draft_model: Option<String>,

        /// Multimodal vision image path (PNG, baseline JPEG, BMP, PPM P6, or raw RGB)
        #[arg(long)]
        image: Option<String>,

        /// Optional multimodal projector GGUF path (auto-detects mmproj-*.gguf beside model)
        #[arg(long)]
        mmproj: Option<String>,

        /// Multimodal audio path (raw f32/s16 PCM or WAV)
        #[arg(long)]
        audio: Option<String>,

        /// Multimodal video path (raw RGB frame sequence)
        #[arg(long)]
        video: Option<String>,
    },

    /// Compute embeddings for encoder models (BERT / BGE / E5)
    Embed {
        /// Model directory or GGUF path
        #[arg(required = true)]
        model: String,

        /// Text or comma-separated token IDs (e.g. "1,2,3,4")
        #[arg(short, long)]
        input: String,

        /// Pooling mode: mean, cls, or last
        #[arg(long, default_value = "mean")]
        pooling: String,

        /// Disable L2 normalization
        #[arg(long)]
        no_normalize: bool,
    },

    /// Evaluate cross-entropy perplexity on a raw text or token-ID file (G3)
    Perplexity {
        /// Model directory or GGUF path
        #[arg(required = true)]
        model: String,

        /// Input file path
        #[arg(short, long)]
        file: String,

        /// Context length per chunk
        #[arg(short, long, default_value_t = 512)]
        context: usize,

        /// Maximum number of chunks to evaluate
        #[arg(long, default_value_t = 40)]
        chunks: usize,
    },

    /// Start OpenAI-compatible HTTP/HTTPS REST server
    Serve {
        /// Port to listen on
        #[arg(short, long, default_value_t = 8080)]
        port: u16,

        /// Default model directory or GGUF path to load
        #[arg(short, long)]
        model: Option<String>,

        /// Path to PEM certificate chain for HTTPS/TLS
        #[arg(long)]
        tls_cert: Option<String>,

        /// Path to PEM private key for HTTPS/TLS
        #[arg(long)]
        tls_key: Option<String>,

        /// Optional Bearer API keys (repeatable)
        #[arg(long)]
        api_key: Vec<String>,

        /// Optional per-key rate limit in requests per minute
        #[arg(long)]
        rate_limit_rpm: Option<u32>,
    },

    /// Run hardware benchmark (real CUDA-event or CPU engine throughput)
    Bench {
        /// Optional model directory or GGUF path
        #[arg(short, long)]
        model: Option<String>,

        /// Number of benchmark decode steps / iterations
        #[arg(short, long, default_value_t = 20)]
        iterations: usize,
    },

    /// Strata-style tuning sweep (measures 6 speculative/gamma configs; saves ~/.air-rs/tuning.json on completion)
    Tune {
        /// Optional model directory or GGUF path
        #[arg(short, long)]
        model: Option<String>,

        /// Tokens generated per candidate measurement
        #[arg(short, long, default_value_t = 12)]
        tokens: usize,
    },

    /// Compute optimal GPU VRAM / CPU SIMD / System RAM / NVMe SSD placement plan for any model
    Plan {
        /// Model directory (with config.json) or GGUF path
        #[arg(required = true)]
        model: String,

        /// Target context length for KV cache tiering
        #[arg(long, default_value_t = 32768)]
        ctx: usize,

        /// Effective weight bits per weight (e.g. 4.5 for Q4_K_M, 1.75 for PTQ1_0)
        #[arg(long, default_value_t = 4.5)]
        bpw: f64,

        /// Optional vision mmproj size in MiB (placed on CPU SIMD when VRAM is tight)
        #[arg(long, default_value_t = 0)]
        vision_mb: u64,

        /// Optional N-gram/Engram lookup table size in MiB (placed on NVMe SSD)
        #[arg(long, default_value_t = 0)]
        ngram_mb: u64,

        /// Optional MTP/drafter head size in MiB
        #[arg(long, default_value_t = 0)]
        mtp_mb: u64,

        /// Output JSON instead of table
        #[arg(long)]
        json: bool,
    },

    /// Profile system hardware (GPU SMs, VRAM, L2 cache, CPU)
    System,

    /// Pull/download model from HuggingFace Hub
    Pull {
        #[arg(required = true)]
        model: String,
    },

    /// Re-quantize safetensors or GGUF weights into UQE Q4_0, Q8_0, Q1_0_g128, or PTQ1_0 format
    Quantize {
        #[arg(required = true)]
        input: String,

        #[arg(required = true)]
        output: String,

        #[arg(short, long, default_value = "Q4_0")]
        format: String,
    },
}
