//! Air.rs brand color palette extracted from `assets/banner-github.png`.
//!
//! Primary surfaces & accents:
//! - Obsidian canvas: `#181820` (`Rgb(24, 24, 32)`)
//! - Deep chrome bar: `#101018` (`Rgb(16, 16, 24)`)
//! - Elevated card:   `#282830` (`Rgb(40, 40, 48)`)
//! - Crisp white:     `#F8F8F8` (`Rgb(248, 248, 248)`)
//! - Slate muted:     `#A0A4B0` (`Rgb(160, 164, 176)`)
//! - Dim border:      `#3B3B48` (`Rgb(59, 59, 72)`)
//! - Flame orange:    `#E74D07` (`Rgb(231, 77, 7)`) — peak rocket pixel
//! - Ember highlight: `#F57C20` (`Rgb(245, 124, 32)`)

use ratatui::style::{Color, Modifier, Style};

#[derive(Debug, Clone, Copy)]
pub struct Theme {
    pub no_color: bool,
    pub bg_canvas: Color,
    pub bg_chrome: Color,
    pub bg_surface: Color,
    pub bg_select: Color,
    pub fg_primary: Color,
    pub fg_muted: Color,
    pub fg_dim: Color,
    pub border: Color,
    pub accent: Color,
    pub ember: Color,
    pub ok: Color,
    pub warn: Color,
    pub err: Color,
}

impl Theme {
    pub fn brand() -> Self {
        let no_color = std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty());
        Self::from_no_color(no_color)
    }

    pub fn from_no_color(no_color: bool) -> Self {
        if no_color {
            return Self {
                no_color: true,
                bg_canvas: Color::Reset,
                bg_chrome: Color::Reset,
                bg_surface: Color::Reset,
                bg_select: Color::Reset,
                fg_primary: Color::Reset,
                fg_muted: Color::Reset,
                fg_dim: Color::Reset,
                border: Color::Reset,
                accent: Color::Reset,
                ember: Color::Reset,
                ok: Color::Reset,
                warn: Color::Reset,
                err: Color::Reset,
            };
        }
        Self {
            no_color: false,
            bg_canvas: Color::Rgb(24, 24, 32),     // #181820
            bg_chrome: Color::Rgb(16, 16, 24),     // #101018
            bg_surface: Color::Rgb(40, 40, 48),    // #282830
            bg_select: Color::Rgb(56, 36, 28),     // subtle flame-tinted row
            fg_primary: Color::Rgb(248, 248, 248), // #F8F8F8
            fg_muted: Color::Rgb(160, 164, 176),   // #A0A4B0
            fg_dim: Color::Rgb(110, 114, 128),     // #6E7280
            border: Color::Rgb(59, 59, 72),        // #3B3B48
            accent: Color::Rgb(231, 77, 7),        // #E74D07
            ember: Color::Rgb(245, 124, 32),       // #F57C20
            ok: Color::Rgb(74, 222, 128),          // #4ADE80
            warn: Color::Rgb(251, 191, 36),        // #FBBF24
            err: Color::Rgb(248, 113, 113),        // #F87171
        }
    }

    pub fn base(&self) -> Style {
        Style::default().bg(self.bg_canvas).fg(self.fg_primary)
    }

    pub fn chrome(&self) -> Style {
        Style::default().bg(self.bg_chrome).fg(self.fg_primary)
    }

    pub fn surface(&self) -> Style {
        Style::default().bg(self.bg_surface).fg(self.fg_primary)
    }

    pub fn accent(&self) -> Style {
        Style::default()
            .fg(self.accent)
            .add_modifier(Modifier::BOLD)
    }

    pub fn ember(&self) -> Style {
        Style::default().fg(self.ember).add_modifier(Modifier::BOLD)
    }

    pub fn tab_active(&self) -> Style {
        if self.no_color {
            Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD)
        } else {
            Style::default()
                .bg(self.accent)
                .fg(self.fg_primary)
                .add_modifier(Modifier::BOLD)
        }
    }

    pub fn tab_inactive(&self) -> Style {
        Style::default().bg(self.bg_chrome).fg(self.fg_muted)
    }

    pub fn border_style(&self, focused: bool) -> Style {
        if focused {
            Style::default()
                .fg(self.accent)
                .add_modifier(if self.no_color {
                    Modifier::BOLD
                } else {
                    Modifier::empty()
                })
        } else {
            Style::default().fg(self.border)
        }
    }

    pub fn row_selected(&self) -> Style {
        if self.no_color {
            Style::default().add_modifier(Modifier::REVERSED)
        } else {
            Style::default()
                .bg(self.bg_select)
                .fg(self.fg_primary)
                .add_modifier(Modifier::BOLD)
        }
    }

    pub fn muted(&self) -> Style {
        Style::default().fg(self.fg_muted)
    }

    pub fn dim(&self) -> Style {
        Style::default().fg(self.fg_dim)
    }

    pub fn ok(&self) -> Style {
        Style::default().fg(self.ok).add_modifier(Modifier::BOLD)
    }

    pub fn warn(&self) -> Style {
        Style::default().fg(self.warn).add_modifier(Modifier::BOLD)
    }

    pub fn err(&self) -> Style {
        Style::default().fg(self.err).add_modifier(Modifier::BOLD)
    }
}
