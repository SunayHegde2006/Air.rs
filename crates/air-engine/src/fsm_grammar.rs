use air_core::types::TokenId;
use serde_json::Value;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub enum FsmConstraint {
    JsonSchema { schema_json: String },
    Regex { pattern: String },
    Choice { allowed_strings: Vec<String> },
}

pub struct FsmGrammarEngine {
    vocab_size: usize,
    vocab: Vec<String>,
    pub constraint: Option<FsmConstraint>,
    pub allowed_tokens: Vec<bool>,
    compiled_regex: Option<CompiledRegex>,
    compiled_schema: Option<Arc<SchemaNode>>,
}

impl FsmGrammarEngine {
    pub fn new(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            vocab: Vec::new(),
            constraint: None,
            allowed_tokens: vec![true; vocab_size],
            compiled_regex: None,
            compiled_schema: None,
        }
    }

    pub fn set_vocab(&mut self, vocab: Vec<String>) {
        if vocab.len() > self.vocab_size {
            self.vocab_size = vocab.len();
            self.allowed_tokens.resize(self.vocab_size, true);
        }
        self.vocab = vocab;
    }

    pub fn with_vocab(mut self, vocab: Vec<String>) -> Self {
        self.set_vocab(vocab);
        self
    }

    pub fn set_json_schema(&mut self, schema_json: &str) {
        self.compiled_regex = None;
        self.compiled_schema = Some(Arc::new(SchemaNode::from_json_str(schema_json)));
        self.constraint = Some(FsmConstraint::JsonSchema {
            schema_json: schema_json.to_string(),
        });
    }

    pub fn set_regex(&mut self, pattern: &str) {
        self.compiled_schema = None;
        self.compiled_regex = CompiledRegex::compile(pattern).ok();
        self.constraint = Some(FsmConstraint::Regex {
            pattern: pattern.to_string(),
        });
    }

    pub fn set_choice(&mut self, allowed_strings: Vec<String>) {
        self.compiled_regex = None;
        self.compiled_schema = None;
        self.constraint = Some(FsmConstraint::Choice { allowed_strings });
    }

    pub fn clear_constraint(&mut self) {
        self.constraint = None;
        self.compiled_regex = None;
        self.compiled_schema = None;
        self.allowed_tokens.fill(true);
    }

    fn token_str(&self, id: usize) -> Option<&str> {
        if !self.vocab.is_empty() {
            return self.vocab.get(id).map(String::as_str);
        }
        None
    }

    fn token_text_or_ascii(&self, id: usize) -> Option<String> {
        if let Some(s) = self.token_str(id) {
            return Some(s.to_string());
        }
        if id < 128 {
            let b = id as u8;
            if b.is_ascii_graphic() || b == b' ' || b == b'\n' || b == b'\r' || b == b'\t' {
                return Some((b as char).to_string());
            }
        }
        None
    }

    fn is_eos_token_text(text: &str) -> bool {
        text.is_empty() || matches!(text, "</s>" | "<|endoftext|>" | "<eos>" | "<|eot_id|>")
    }

    pub fn update_allowed_tokens(&mut self, current_tokens: &[TokenId]) {
        if self.allowed_tokens.len() != self.vocab_size {
            self.allowed_tokens = vec![true; self.vocab_size];
        }

        let Some(constraint) = self.constraint.clone() else {
            self.allowed_tokens.fill(true);
            return;
        };

        let mut prefix = String::new();
        for &tok in current_tokens {
            if let Some(t) = self.token_text_or_ascii(tok as usize) {
                if !Self::is_eos_token_text(&t) {
                    prefix.push_str(&t);
                }
            }
        }

        match constraint {
            FsmConstraint::Choice { allowed_strings } => {
                self.update_choice(&prefix, &allowed_strings);
            }
            FsmConstraint::Regex { ref pattern } => {
                if self.compiled_regex.is_none() {
                    self.compiled_regex = CompiledRegex::compile(pattern).ok();
                }
                self.update_regex(&prefix);
            }
            FsmConstraint::JsonSchema { ref schema_json } => {
                if self.compiled_schema.is_none() {
                    self.compiled_schema = Some(Arc::new(SchemaNode::from_json_str(schema_json)));
                }
                self.update_json_schema(&prefix);
            }
        }
    }

    fn update_choice(&mut self, prefix: &str, allowed_strings: &[String]) {
        let is_complete_match = allowed_strings.iter().any(|s| s == prefix);
        for id in 0..self.vocab_size {
            let Some(tok) = self.token_text_or_ascii(id) else {
                self.allowed_tokens[id] = false;
                continue;
            };
            if Self::is_eos_token_text(&tok) {
                self.allowed_tokens[id] = is_complete_match;
                continue;
            }
            let mut candidate = String::with_capacity(prefix.len() + tok.len());
            candidate.push_str(prefix);
            candidate.push_str(&tok);
            self.allowed_tokens[id] = allowed_strings.iter().any(|s| s.starts_with(&candidate));
        }
    }

    fn update_regex(&mut self, prefix: &str) {
        let Some(ref regex) = self.compiled_regex else {
            self.allowed_tokens.fill(false);
            return;
        };
        let state = regex.advance_str(&regex.initial_state(), prefix);
        let can_finish = regex.is_accepting(&state);

        for id in 0..self.vocab_size {
            let Some(tok) = self.token_text_or_ascii(id) else {
                self.allowed_tokens[id] = false;
                continue;
            };
            if Self::is_eos_token_text(&tok) {
                self.allowed_tokens[id] = can_finish;
                continue;
            }
            let next = regex.advance_str(&state, &tok);
            self.allowed_tokens[id] = regex.can_still_accept(&next);
        }
    }

    fn update_json_schema(&mut self, prefix: &str) {
        let Some(ref schema) = self.compiled_schema else {
            self.allowed_tokens.fill(false);
            return;
        };
        let mut base_state = JsonParserState::new(Arc::clone(schema));
        if !base_state.feed_str(prefix) {
            self.allowed_tokens.fill(false);
            return;
        }
        let can_finish = base_state.is_complete();

        for id in 0..self.vocab_size {
            let Some(tok) = self.token_text_or_ascii(id) else {
                self.allowed_tokens[id] = false;
                continue;
            };
            if Self::is_eos_token_text(&tok) {
                self.allowed_tokens[id] = can_finish;
                continue;
            }
            let mut next = base_state.clone();
            self.allowed_tokens[id] = next.feed_str(&tok);
        }
    }

    pub fn apply_mask(&self, logits: &mut [f32]) {
        for (i, &allowed) in self.allowed_tokens.iter().enumerate() {
            if !allowed && i < logits.len() {
                logits[i] = f32::NEG_INFINITY;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Regex Thompson NFA (prefix-capable incremental matcher)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum CharMatcher {
    AnyNonNewline,
    Exact(char),
    Class {
        negated: bool,
        ranges: Vec<(char, char)>,
    },
}

impl CharMatcher {
    fn matches(&self, ch: char) -> bool {
        match self {
            CharMatcher::AnyNonNewline => ch != '\n',
            CharMatcher::Exact(c) => ch == *c,
            CharMatcher::Class { negated, ranges } => {
                let hit = ranges.iter().any(|&(lo, hi)| ch >= lo && ch <= hi);
                if *negated {
                    !hit
                } else {
                    hit
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
enum RegexAst {
    Empty,
    EndAnchor,
    Atom(CharMatcher),
    Concat(Vec<RegexAst>),
    Alt(Vec<RegexAst>),
    Repeat {
        inner: Box<RegexAst>,
        min: usize,
        max: Option<usize>,
    },
}

struct RegexParser {
    chars: Vec<char>,
    pos: usize,
}

impl RegexParser {
    fn parse(pattern: &str) -> Result<RegexAst, String> {
        let mut p = Self {
            chars: pattern.chars().collect(),
            pos: 0,
        };
        let ast = p.parse_alt()?;
        if p.pos < p.chars.len() {
            return Err(format!("unexpected char '{}' at {}", p.chars[p.pos], p.pos));
        }
        Ok(ast)
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += 1;
        Some(c)
    }

    fn parse_alt(&mut self) -> Result<RegexAst, String> {
        let mut branches = vec![self.parse_concat()?];
        while self.peek() == Some('|') {
            self.next();
            branches.push(self.parse_concat()?);
        }
        if branches.len() == 1 {
            Ok(branches.pop().unwrap())
        } else {
            Ok(RegexAst::Alt(branches))
        }
    }

    fn parse_concat(&mut self) -> Result<RegexAst, String> {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == ')' || c == '|' {
                break;
            }
            if c == '^' && items.is_empty() && self.pos == 0 {
                self.next();
                continue;
            }
            let atom = if c == '$' {
                self.next();
                RegexAst::EndAnchor
            } else {
                self.parse_atom()?
            };
            let repeated = self.parse_quantifier(atom)?;
            items.push(repeated);
        }
        if items.is_empty() {
            Ok(RegexAst::Empty)
        } else if items.len() == 1 {
            Ok(items.pop().unwrap())
        } else {
            Ok(RegexAst::Concat(items))
        }
    }

    fn parse_atom(&mut self) -> Result<RegexAst, String> {
        let c = self
            .next()
            .ok_or_else(|| "unexpected end of regex".to_string())?;
        match c {
            '(' => {
                if self.chars.get(self.pos) == Some(&'?')
                    && self.chars.get(self.pos + 1) == Some(&':')
                {
                    self.pos += 2;
                }
                let inner = self.parse_alt()?;
                if self.next() != Some(')') {
                    return Err("unclosed '('".into());
                }
                Ok(inner)
            }
            '[' => self.parse_class(),
            '.' => Ok(RegexAst::Atom(CharMatcher::AnyNonNewline)),
            '\\' => Ok(RegexAst::Atom(self.parse_escape()?)),
            '*' | '+' | '?' | '{' => Err(format!("unexpected quantifier '{c}'")),
            other => Ok(RegexAst::Atom(CharMatcher::Exact(other))),
        }
    }

    fn parse_escape(&mut self) -> Result<CharMatcher, String> {
        let esc = self.next().ok_or_else(|| "dangling escape".to_string())?;
        Ok(match esc {
            'd' => CharMatcher::Class {
                negated: false,
                ranges: vec![('0', '9')],
            },
            'D' => CharMatcher::Class {
                negated: true,
                ranges: vec![('0', '9')],
            },
            'w' => CharMatcher::Class {
                negated: false,
                ranges: vec![('0', '9'), ('A', 'Z'), ('a', 'z'), ('_', '_')],
            },
            'W' => CharMatcher::Class {
                negated: true,
                ranges: vec![('0', '9'), ('A', 'Z'), ('a', 'z'), ('_', '_')],
            },
            's' => CharMatcher::Class {
                negated: false,
                ranges: vec![(' ', ' '), ('\t', '\t'), ('\n', '\n'), ('\r', '\r')],
            },
            'S' => CharMatcher::Class {
                negated: true,
                ranges: vec![(' ', ' '), ('\t', '\t'), ('\n', '\n'), ('\r', '\r')],
            },
            'n' => CharMatcher::Exact('\n'),
            'r' => CharMatcher::Exact('\r'),
            't' => CharMatcher::Exact('\t'),
            other => CharMatcher::Exact(other),
        })
    }

    fn parse_class(&mut self) -> Result<RegexAst, String> {
        let negated = if self.peek() == Some('^') {
            self.next();
            true
        } else {
            false
        };
        let mut ranges = Vec::new();
        let mut first = true;
        while let Some(c) = self.next() {
            if c == ']' && !first {
                return Ok(RegexAst::Atom(CharMatcher::Class { negated, ranges }));
            }
            first = false;
            if c == '\\' {
                match self.parse_escape()? {
                    CharMatcher::Exact(ec) => {
                        if self.peek() == Some('-') && self.chars.get(self.pos + 1) != Some(&']') {
                            self.next();
                            let hi = self.next().ok_or_else(|| "unclosed class".to_string())?;
                            ranges.push((ec, hi));
                        } else {
                            ranges.push((ec, ec));
                        }
                    }
                    CharMatcher::Class {
                        negated: false,
                        ranges: sub,
                    } => ranges.extend(sub),
                    _ => {}
                }
            } else if self.peek() == Some('-') && self.chars.get(self.pos + 1) != Some(&']') {
                self.next();
                let hi = self.next().ok_or_else(|| "unclosed class".to_string())?;
                ranges.push((c, hi));
            } else {
                ranges.push((c, c));
            }
        }
        Err("unclosed '['".into())
    }

    fn parse_quantifier(&mut self, atom: RegexAst) -> Result<RegexAst, String> {
        let Some(c) = self.peek() else {
            return Ok(atom);
        };
        let (min, max) = match c {
            '*' => {
                self.next();
                (0, None)
            }
            '+' => {
                self.next();
                (1, None)
            }
            '?' => {
                self.next();
                (0, Some(1))
            }
            '{' => {
                let save = self.pos;
                self.next();
                if let Some((lo, hi)) = self.try_parse_brace_range() {
                    (lo, hi)
                } else {
                    self.pos = save;
                    return Ok(atom);
                }
            }
            _ => return Ok(atom),
        };
        if self.peek() == Some('?') {
            self.next();
        }
        Ok(RegexAst::Repeat {
            inner: Box::new(atom),
            min,
            max,
        })
    }

    fn try_parse_brace_range(&mut self) -> Option<(usize, Option<usize>)> {
        let min = self.parse_digits()?;
        let max = if self.peek() == Some(',') {
            self.next();
            if self.peek() == Some('}') {
                None
            } else {
                Some(self.parse_digits()?)
            }
        } else {
            Some(min)
        };
        if self.next() != Some('}') {
            return None;
        }
        Some((min.min(64), max.map(|m| m.min(64))))
    }

    fn parse_digits(&mut self) -> Option<usize> {
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                self.next();
            } else {
                break;
            }
        }
        if self.pos == start {
            return None;
        }
        let s: String = self.chars[start..self.pos].iter().collect();
        s.parse().ok()
    }
}

#[derive(Debug, Clone)]
enum NfaEdge {
    Eps(usize),
    Char(CharMatcher, usize),
    End(usize),
}

struct CompiledRegex {
    states: Vec<Vec<NfaEdge>>,
    start: usize,
    accept: usize,
    can_reach_accept: Vec<bool>,
}

impl CompiledRegex {
    fn compile(pattern: &str) -> Result<Self, String> {
        let ast = RegexParser::parse(pattern)?;
        let mut states = Vec::new();
        let (start, accept) = Self::build_ast(&ast, &mut states);

        let n = states.len();
        let mut rev = vec![Vec::new(); n];
        for (u, edges) in states.iter().enumerate() {
            for e in edges {
                let v = match e {
                    NfaEdge::Eps(v) | NfaEdge::Char(_, v) | NfaEdge::End(v) => *v,
                };
                rev[v].push(u);
            }
        }
        let mut can_reach_accept = vec![false; n];
        let mut q = VecDeque::new();
        can_reach_accept[accept] = true;
        q.push_back(accept);
        while let Some(v) = q.pop_front() {
            for &u in &rev[v] {
                if !can_reach_accept[u] {
                    can_reach_accept[u] = true;
                    q.push_back(u);
                }
            }
        }

        Ok(Self {
            states,
            start,
            accept,
            can_reach_accept,
        })
    }

    fn new_state(states: &mut Vec<Vec<NfaEdge>>) -> usize {
        let id = states.len();
        states.push(Vec::new());
        id
    }

    fn build_ast(ast: &RegexAst, states: &mut Vec<Vec<NfaEdge>>) -> (usize, usize) {
        match ast {
            RegexAst::Empty => {
                let s = Self::new_state(states);
                let e = Self::new_state(states);
                states[s].push(NfaEdge::Eps(e));
                (s, e)
            }
            RegexAst::EndAnchor => {
                let s = Self::new_state(states);
                let e = Self::new_state(states);
                states[s].push(NfaEdge::End(e));
                (s, e)
            }
            RegexAst::Atom(m) => {
                let s = Self::new_state(states);
                let e = Self::new_state(states);
                states[s].push(NfaEdge::Char(m.clone(), e));
                (s, e)
            }
            RegexAst::Concat(items) => {
                if items.is_empty() {
                    return Self::build_ast(&RegexAst::Empty, states);
                }
                let (first_s, mut prev_e) = Self::build_ast(&items[0], states);
                for item in &items[1..] {
                    let (s, e) = Self::build_ast(item, states);
                    states[prev_e].push(NfaEdge::Eps(s));
                    prev_e = e;
                }
                (first_s, prev_e)
            }
            RegexAst::Alt(branches) => {
                let s = Self::new_state(states);
                let e = Self::new_state(states);
                for b in branches {
                    let (bs, be) = Self::build_ast(b, states);
                    states[s].push(NfaEdge::Eps(bs));
                    states[be].push(NfaEdge::Eps(e));
                }
                (s, e)
            }
            RegexAst::Repeat { inner, min, max } => {
                let mut parts = Vec::new();
                for _ in 0..*min {
                    parts.push((**inner).clone());
                }
                match max {
                    Some(mx) => {
                        for _ in *min..*mx {
                            parts.push(RegexAst::Alt(vec![(**inner).clone(), RegexAst::Empty]));
                        }
                        Self::build_ast(&RegexAst::Concat(parts), states)
                    }
                    None => {
                        let s_star = Self::new_state(states);
                        let e_star = Self::new_state(states);
                        let (is, ie) = Self::build_ast(inner, states);
                        states[s_star].push(NfaEdge::Eps(is));
                        states[s_star].push(NfaEdge::Eps(e_star));
                        states[ie].push(NfaEdge::Eps(is));
                        states[ie].push(NfaEdge::Eps(e_star));
                        if parts.is_empty() {
                            (s_star, e_star)
                        } else {
                            let (ms, me) = Self::build_ast(&RegexAst::Concat(parts), states);
                            states[me].push(NfaEdge::Eps(s_star));
                            (ms, e_star)
                        }
                    }
                }
            }
        }
    }

    fn eps_closure(&self, seeds: &[usize]) -> Vec<bool> {
        let mut active = vec![false; self.states.len()];
        let mut stack = Vec::new();
        for &s in seeds {
            if !active[s] {
                active[s] = true;
                stack.push(s);
            }
        }
        while let Some(u) = stack.pop() {
            for edge in &self.states[u] {
                if let NfaEdge::Eps(v) = edge {
                    if !active[*v] {
                        active[*v] = true;
                        stack.push(*v);
                    }
                }
            }
        }
        active
    }

    fn initial_state(&self) -> Vec<bool> {
        self.eps_closure(&[self.start])
    }

    fn advance_str(&self, state: &[bool], s: &str) -> Vec<bool> {
        let mut cur = state.to_vec();
        for ch in s.chars() {
            let mut next_seeds = Vec::new();
            for (u, &is_on) in cur.iter().enumerate() {
                if !is_on {
                    continue;
                }
                for edge in &self.states[u] {
                    if let NfaEdge::Char(matcher, v) = edge {
                        if matcher.matches(ch) {
                            next_seeds.push(*v);
                        }
                    }
                }
            }
            cur = self.eps_closure(&next_seeds);
            if !cur.iter().any(|&b| b) {
                break;
            }
        }
        cur
    }

    fn can_still_accept(&self, state: &[bool]) -> bool {
        state
            .iter()
            .enumerate()
            .any(|(i, &on)| on && self.can_reach_accept[i])
    }

    fn is_accepting(&self, state: &[bool]) -> bool {
        if state.get(self.accept).copied().unwrap_or(false) {
            return true;
        }
        let mut seeds = Vec::new();
        for (u, &on) in state.iter().enumerate() {
            if on {
                for edge in &self.states[u] {
                    if let NfaEdge::End(v) = edge {
                        seeds.push(*v);
                    }
                }
            }
        }
        if seeds.is_empty() {
            return false;
        }
        let closed = self.eps_closure(&seeds);
        closed.get(self.accept).copied().unwrap_or(false)
    }
}

// ---------------------------------------------------------------------------
// JSON + JSON Schema structural state machine
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SchemaNode {
    types: Vec<JsonType>,
    properties: HashMap<String, Arc<SchemaNode>>,
    required: BTreeSet<String>,
    additional_properties: Option<Arc<SchemaNode>>,
    allow_additional: bool,
    items: Option<Arc<SchemaNode>>,
    min_items: usize,
    enum_strings: Option<Vec<String>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonType {
    Object,
    Array,
    String,
    Number,
    Integer,
    Boolean,
    Null,
}

impl SchemaNode {
    fn any() -> Self {
        Self {
            types: Vec::new(),
            properties: HashMap::new(),
            required: BTreeSet::new(),
            additional_properties: None,
            allow_additional: true,
            items: None,
            min_items: 0,
            enum_strings: None,
        }
    }

    fn from_json_str(s: &str) -> Self {
        match serde_json::from_str::<Value>(s) {
            Ok(v) => Self::from_value(&v),
            Err(_) => Self::any(),
        }
    }

    fn from_value(v: &Value) -> Self {
        let Some(obj) = v.as_object() else {
            return Self::any();
        };
        let mut types = Vec::new();
        if let Some(tval) = obj.get("type") {
            match tval {
                Value::String(s) => {
                    if let Some(jt) = Self::parse_type(s) {
                        types.push(jt);
                    }
                }
                Value::Array(arr) => {
                    for item in arr {
                        if let Some(s) = item.as_str() {
                            if let Some(jt) = Self::parse_type(s) {
                                types.push(jt);
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        let mut properties = HashMap::new();
        if let Some(props) = obj.get("properties").and_then(|p| p.as_object()) {
            for (k, pv) in props {
                properties.insert(k.clone(), Arc::new(Self::from_value(pv)));
            }
        }

        let mut required = BTreeSet::new();
        if let Some(req) = obj.get("required").and_then(|r| r.as_array()) {
            for r in req {
                if let Some(s) = r.as_str() {
                    required.insert(s.to_string());
                }
            }
        }

        let (allow_additional, additional_properties) = match obj.get("additionalProperties") {
            Some(Value::Bool(false)) => (false, None),
            Some(Value::Bool(true)) | None => (true, None),
            Some(other) => (true, Some(Arc::new(Self::from_value(other)))),
        };

        let items = obj.get("items").map(|iv| Arc::new(Self::from_value(iv)));
        let min_items = obj.get("minItems").and_then(|m| m.as_u64()).unwrap_or(0) as usize;

        let enum_strings = obj.get("enum").and_then(|e| e.as_array()).map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect::<Vec<_>>()
        });
        if enum_strings.as_ref().is_some_and(|e| !e.is_empty()) && types.is_empty() {
            types.push(JsonType::String);
        }

        Self {
            types,
            properties,
            required,
            additional_properties,
            allow_additional,
            items,
            min_items,
            enum_strings,
        }
    }

    fn parse_type(s: &str) -> Option<JsonType> {
        match s {
            "object" => Some(JsonType::Object),
            "array" => Some(JsonType::Array),
            "string" => Some(JsonType::String),
            "number" => Some(JsonType::Number),
            "integer" => Some(JsonType::Integer),
            "boolean" => Some(JsonType::Boolean),
            "null" => Some(JsonType::Null),
            _ => None,
        }
    }

    fn allows_type(&self, t: JsonType) -> bool {
        if self.types.is_empty() {
            return true;
        }
        if t == JsonType::Number && self.types.contains(&JsonType::Integer) {
            return true;
        }
        self.types.contains(&t)
    }

    fn integer_only(&self) -> bool {
        !self.types.is_empty()
            && self.types.contains(&JsonType::Integer)
            && !self.types.contains(&JsonType::Number)
    }

    fn property_schema(&self, key: &str) -> Arc<SchemaNode> {
        if let Some(s) = self.properties.get(key) {
            Arc::clone(s)
        } else if let Some(s) = &self.additional_properties {
            Arc::clone(s)
        } else {
            Arc::new(SchemaNode::any())
        }
    }

    fn item_schema(&self) -> Arc<SchemaNode> {
        self.items
            .as_ref()
            .map(Arc::clone)
            .unwrap_or_else(|| Arc::new(SchemaNode::any()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumPhase {
    NegOrFirstDigit,
    LeadingZero,
    IntDigits,
    DotFirstDigit,
    FracDigits,
    ExpSignOrDigit,
    ExpFirstDigit,
    ExpDigits,
}

#[derive(Debug, Clone)]
struct NumberState {
    phase: NumPhase,
    integer_only: bool,
}

impl NumberState {
    fn is_valid_end(&self) -> bool {
        matches!(
            self.phase,
            NumPhase::LeadingZero
                | NumPhase::IntDigits
                | NumPhase::FracDigits
                | NumPhase::ExpDigits
        )
    }

    fn step(&mut self, ch: char) -> Result<bool, ()> {
        match self.phase {
            NumPhase::NegOrFirstDigit => {
                if ch == '0' {
                    self.phase = NumPhase::LeadingZero;
                    Ok(true)
                } else if ('1'..='9').contains(&ch) {
                    self.phase = NumPhase::IntDigits;
                    Ok(true)
                } else {
                    Err(())
                }
            }
            NumPhase::LeadingZero => match ch {
                '.' if !self.integer_only => {
                    self.phase = NumPhase::DotFirstDigit;
                    Ok(true)
                }
                'e' | 'E' if !self.integer_only => {
                    self.phase = NumPhase::ExpSignOrDigit;
                    Ok(true)
                }
                '0'..='9' => Err(()),
                _ => Ok(false),
            },
            NumPhase::IntDigits => match ch {
                '0'..='9' => Ok(true),
                '.' if !self.integer_only => {
                    self.phase = NumPhase::DotFirstDigit;
                    Ok(true)
                }
                'e' | 'E' if !self.integer_only => {
                    self.phase = NumPhase::ExpSignOrDigit;
                    Ok(true)
                }
                _ => Ok(false),
            },
            NumPhase::DotFirstDigit => {
                if ch.is_ascii_digit() {
                    self.phase = NumPhase::FracDigits;
                    Ok(true)
                } else {
                    Err(())
                }
            }
            NumPhase::FracDigits => match ch {
                '0'..='9' => Ok(true),
                'e' | 'E' => {
                    self.phase = NumPhase::ExpSignOrDigit;
                    Ok(true)
                }
                _ => Ok(false),
            },
            NumPhase::ExpSignOrDigit => {
                if ch == '+' || ch == '-' {
                    self.phase = NumPhase::ExpFirstDigit;
                    Ok(true)
                } else if ch.is_ascii_digit() {
                    self.phase = NumPhase::ExpDigits;
                    Ok(true)
                } else {
                    Err(())
                }
            }
            NumPhase::ExpFirstDigit => {
                if ch.is_ascii_digit() {
                    self.phase = NumPhase::ExpDigits;
                    Ok(true)
                } else {
                    Err(())
                }
            }
            NumPhase::ExpDigits => {
                if ch.is_ascii_digit() {
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ObjPhase {
    KeyOrClose,
    Colon,
    CommaOrClose,
    KeyOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrPhase {
    ElemOrClose,
    CommaOrClose,
    ElemOnly,
}

#[derive(Debug, Clone)]
enum Frame {
    Object {
        schema: Arc<SchemaNode>,
        phase: ObjPhase,
        seen_keys: BTreeSet<String>,
        pending_key: String,
    },
    Array {
        schema: Arc<SchemaNode>,
        phase: ArrPhase,
        count: usize,
    },
}

#[derive(Debug, Clone)]
enum JsonMode {
    ExpectValue(Arc<SchemaNode>),
    ContainerTop,
    InString {
        for_key: bool,
        schema: Arc<SchemaNode>,
        buf: String,
        escaped: bool,
        unicode_rem: u8,
    },
    InNumber(NumberState),
    InLiteral {
        target: &'static str,
        pos: usize,
    },
    Done,
}

#[derive(Debug, Clone)]
struct JsonParserState {
    stack: Vec<Frame>,
    mode: JsonMode,
}

impl JsonParserState {
    fn new(root_schema: Arc<SchemaNode>) -> Self {
        Self {
            stack: Vec::new(),
            mode: JsonMode::ExpectValue(root_schema),
        }
    }

    fn is_complete(&self) -> bool {
        match &self.mode {
            JsonMode::Done => true,
            JsonMode::InNumber(ns) => self.stack.is_empty() && ns.is_valid_end(),
            _ => false,
        }
    }

    fn feed_str(&mut self, s: &str) -> bool {
        for ch in s.chars() {
            if !self.feed_char(ch) {
                return false;
            }
        }
        true
    }

    fn finish_value(&mut self) {
        if self.stack.is_empty() {
            self.mode = JsonMode::Done;
        } else {
            self.mode = JsonMode::ContainerTop;
        }
    }

    fn can_close_object(schema: &SchemaNode, seen_keys: &BTreeSet<String>) -> bool {
        schema.required.iter().all(|k| seen_keys.contains(k))
    }

    fn can_add_another_key(schema: &SchemaNode, seen_keys: &BTreeSet<String>) -> bool {
        schema.allow_additional || schema.properties.keys().any(|k| !seen_keys.contains(k))
    }

    fn feed_char(&mut self, ch: char) -> bool {
        loop {
            match &mut self.mode {
                JsonMode::Done => {
                    return ch.is_ascii_whitespace();
                }
                JsonMode::InLiteral { target, pos } => {
                    let bytes = target.as_bytes();
                    if *pos < bytes.len() && ch == bytes[*pos] as char {
                        *pos += 1;
                        if *pos == bytes.len() {
                            self.finish_value();
                        }
                        return true;
                    }
                    return false;
                }
                JsonMode::InNumber(ns) => {
                    match ns.step(ch) {
                        Ok(true) => return true,
                        Ok(false) => {
                            if !ns.is_valid_end() {
                                return false;
                            }
                            self.finish_value();
                            // fall through to re-process `ch` in parent container/Done
                        }
                        Err(()) => return false,
                    }
                }
                JsonMode::InString {
                    for_key,
                    schema,
                    buf,
                    escaped,
                    unicode_rem,
                } => {
                    if *unicode_rem > 0 {
                        if ch.is_ascii_hexdigit() {
                            *unicode_rem -= 1;
                            return true;
                        }
                        return false;
                    }
                    if *escaped {
                        *escaped = false;
                        match ch {
                            '"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't' => return true,
                            'u' => {
                                *unicode_rem = 4;
                                return true;
                            }
                            _ => return false,
                        }
                    }
                    if ch == '\\' {
                        if *for_key && !schema.allow_additional {
                            return false;
                        }
                        *escaped = true;
                        return true;
                    }
                    if (ch as u32) < 0x20 {
                        return false;
                    }
                    if ch == '"' {
                        let is_key = *for_key;
                        let finished = std::mem::take(buf);
                        if is_key {
                            if let Some(Frame::Object {
                                schema: obj_schema,
                                phase,
                                seen_keys: _,
                                pending_key,
                            }) = self.stack.last_mut()
                            {
                                if !obj_schema.allow_additional
                                    && !obj_schema.properties.contains_key(&finished)
                                {
                                    return false;
                                }
                                *pending_key = finished;
                                *phase = ObjPhase::Colon;
                                self.mode = JsonMode::ContainerTop;
                                return true;
                            }
                            return false;
                        } else {
                            if let Some(ref allowed) = schema.enum_strings {
                                if !allowed.iter().any(|s| s == &finished) {
                                    return false;
                                }
                            }
                            self.finish_value();
                            return true;
                        }
                    }
                    buf.push(ch);
                    if *for_key && !schema.allow_additional {
                        let seen_keys = match self.stack.last() {
                            Some(Frame::Object { seen_keys, .. }) => seen_keys,
                            _ => return false,
                        };
                        if !schema
                            .properties
                            .keys()
                            .any(|k| !seen_keys.contains(k) && k.starts_with(buf.as_str()))
                        {
                            return false;
                        }
                    } else if !*for_key {
                        if let Some(ref allowed) = schema.enum_strings {
                            if !allowed.iter().any(|s| s.starts_with(buf.as_str())) {
                                return false;
                            }
                        }
                    }
                    return true;
                }
                JsonMode::ExpectValue(schema) => {
                    if ch.is_ascii_whitespace() {
                        return true;
                    }
                    let schema = Arc::clone(schema);
                    match ch {
                        '{' if schema.allows_type(JsonType::Object) => {
                            self.stack.push(Frame::Object {
                                schema,
                                phase: ObjPhase::KeyOrClose,
                                seen_keys: BTreeSet::new(),
                                pending_key: String::new(),
                            });
                            self.mode = JsonMode::ContainerTop;
                            return true;
                        }
                        '[' if schema.allows_type(JsonType::Array) => {
                            self.stack.push(Frame::Array {
                                schema,
                                phase: ArrPhase::ElemOrClose,
                                count: 0,
                            });
                            self.mode = JsonMode::ContainerTop;
                            return true;
                        }
                        '"' if schema.allows_type(JsonType::String) => {
                            self.mode = JsonMode::InString {
                                for_key: false,
                                schema,
                                buf: String::new(),
                                escaped: false,
                                unicode_rem: 0,
                            };
                            return true;
                        }
                        '-' | '0'..='9' if schema.allows_type(JsonType::Number) => {
                            let phase = if ch == '-' {
                                NumPhase::NegOrFirstDigit
                            } else if ch == '0' {
                                NumPhase::LeadingZero
                            } else {
                                NumPhase::IntDigits
                            };
                            self.mode = JsonMode::InNumber(NumberState {
                                phase,
                                integer_only: schema.integer_only(),
                            });
                            return true;
                        }
                        't' if schema.allows_type(JsonType::Boolean) => {
                            self.mode = JsonMode::InLiteral {
                                target: "true",
                                pos: 1,
                            };
                            return true;
                        }
                        'f' if schema.allows_type(JsonType::Boolean) => {
                            self.mode = JsonMode::InLiteral {
                                target: "false",
                                pos: 1,
                            };
                            return true;
                        }
                        'n' if schema.allows_type(JsonType::Null) => {
                            self.mode = JsonMode::InLiteral {
                                target: "null",
                                pos: 1,
                            };
                            return true;
                        }
                        _ => return false,
                    }
                }
                JsonMode::ContainerTop => {
                    if ch.is_ascii_whitespace() {
                        return true;
                    }
                    let Some(frame) = self.stack.last_mut() else {
                        self.mode = JsonMode::Done;
                        continue;
                    };
                    match frame {
                        Frame::Object {
                            schema,
                            phase,
                            seen_keys,
                            pending_key,
                        } => match *phase {
                            ObjPhase::KeyOrClose => {
                                if ch == '"' && Self::can_add_another_key(schema, seen_keys) {
                                    let s = Arc::clone(schema);
                                    self.mode = JsonMode::InString {
                                        for_key: true,
                                        schema: s,
                                        buf: String::new(),
                                        escaped: false,
                                        unicode_rem: 0,
                                    };
                                    return true;
                                }
                                if ch == '}' && Self::can_close_object(schema, seen_keys) {
                                    self.stack.pop();
                                    self.finish_value();
                                    return true;
                                }
                                return false;
                            }
                            ObjPhase::Colon => {
                                if ch == ':' {
                                    let key = std::mem::take(pending_key);
                                    seen_keys.insert(key.clone());
                                    let val_schema = schema.property_schema(&key);
                                    *phase = ObjPhase::CommaOrClose;
                                    self.mode = JsonMode::ExpectValue(val_schema);
                                    return true;
                                }
                                return false;
                            }
                            ObjPhase::CommaOrClose => {
                                if ch == ',' && Self::can_add_another_key(schema, seen_keys) {
                                    *phase = ObjPhase::KeyOnly;
                                    return true;
                                }
                                if ch == '}' && Self::can_close_object(schema, seen_keys) {
                                    self.stack.pop();
                                    self.finish_value();
                                    return true;
                                }
                                return false;
                            }
                            ObjPhase::KeyOnly => {
                                if ch == '"' {
                                    let s = Arc::clone(schema);
                                    self.mode = JsonMode::InString {
                                        for_key: true,
                                        schema: s,
                                        buf: String::new(),
                                        escaped: false,
                                        unicode_rem: 0,
                                    };
                                    return true;
                                }
                                return false;
                            }
                        },
                        Frame::Array {
                            schema,
                            phase,
                            count,
                        } => match *phase {
                            ArrPhase::ElemOrClose => {
                                if ch == ']' && *count >= schema.min_items {
                                    self.stack.pop();
                                    self.finish_value();
                                    return true;
                                }
                                let item_schema = schema.item_schema();
                                *count += 1;
                                *phase = ArrPhase::CommaOrClose;
                                self.mode = JsonMode::ExpectValue(item_schema);
                                // re-process `ch` in ExpectValue(item_schema)
                            }
                            ArrPhase::CommaOrClose => {
                                if ch == ',' {
                                    *phase = ArrPhase::ElemOnly;
                                    return true;
                                }
                                if ch == ']' && *count >= schema.min_items {
                                    self.stack.pop();
                                    self.finish_value();
                                    return true;
                                }
                                return false;
                            }
                            ArrPhase::ElemOnly => {
                                let item_schema = schema.item_schema();
                                *count += 1;
                                *phase = ArrPhase::CommaOrClose;
                                self.mode = JsonMode::ExpectValue(item_schema);
                                // re-process `ch` in ExpectValue(item_schema)
                            }
                        },
                    }
                }
            }
        }
    }
}
