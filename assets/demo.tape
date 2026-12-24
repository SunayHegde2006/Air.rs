Output assets/tui_demo.gif

Set Shell "bash"
Set FontSize 14
Set Width 1200
Set Height 680
Set Padding 16
Set Theme { "name": "Air.rs", "black": "#101018", "red": "#EF4444", "green": "#4ADE80", "yellow": "#F57C20", "blue": "#60A5FA", "magenta": "#C084FC", "cyan": "#38BDF8", "white": "#F8F8F8", "brightBlack": "#6E7280", "brightRed": "#F87171", "brightGreen": "#86EFAC", "brightYellow": "#FDBA74", "brightBlue": "#93C5FD", "brightMagenta": "#D8B4FE", "brightCyan": "#7DD3FC", "brightWhite": "#FFFFFF", "background": "#181820", "foreground": "#F8F8F8", "selection": "#38241C", "cursor": "#E74D07" }
Set TypingSpeed 45ms
Set Framerate 12

# 1. Open Air.rs TUI in Flame Orange #E74D07 (real v2.1.0 release binary)
Hide
Type "./target/release/air-rs"
Enter
Sleep 1.2s
Show

# Opening screen (~2.0s)
Sleep 2.0s

# 2. Open Command Palette (Ctrl+P) -> Models -> Load llama fixture (~3.5s)
Ctrl+P
Sleep 0.6s
Type "Models"
Sleep 0.5s
Enter
Sleep 1.0s
Down
Down
Down
Down
Down
Down
Down
Down
Down
Down
Sleep 0.5s
Enter
Sleep 1.2s

# 3. Stream a response in Chat (~4.5s)
Type "Explain tiered placement in one sentence."
Sleep 0.3s
Enter
Sleep 4.2s

# 4. Toggle /serve live to start the OpenAI/Anthropic HTTP server (~4.0s)
Type "/serve"
Sleep 0.5s
Enter
Sleep 3.5s
