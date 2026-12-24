use super::ChatMessage;
use crate::error::{AirError, Result};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

#[derive(Clone, Debug)]
enum Val {
    Null,
    Bool(bool),
    Int(i64),
    Str(String),
    List(Vec<Val>),
    Map(Vec<(String, Val)>),
    Namespace(Rc<RefCell<HashMap<String, Val>>>),
}

impl Val {
    fn truthy(&self) -> bool {
        match self {
            Val::Null => false,
            Val::Bool(b) => *b,
            Val::Int(i) => *i != 0,
            Val::Str(s) => !s.is_empty(),
            Val::List(v) => !v.is_empty(),
            Val::Map(m) => !m.is_empty(),
            Val::Namespace(ns) => !ns.borrow().is_empty(),
        }
    }

    fn as_text(&self) -> String {
        match self {
            Val::Null => String::new(),
            Val::Bool(b) => {
                if *b {
                    "True".into()
                } else {
                    "False".into()
                }
            }
            Val::Int(i) => i.to_string(),
            Val::Str(s) => s.clone(),
            Val::List(_) | Val::Map(_) | Val::Namespace(_) => String::new(),
        }
    }

    fn eq_val(&self, other: &Val) -> bool {
        match (self, other) {
            (Val::Null, Val::Null) => true,
            (Val::Bool(a), Val::Bool(b)) => a == b,
            (Val::Int(a), Val::Int(b)) => a == b,
            (Val::Str(a), Val::Str(b)) => a == b,
            _ => false,
        }
    }

    fn get_key(&self, key: &str) -> Val {
        match self {
            Val::Map(entries) => entries
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.clone())
                .unwrap_or(Val::Null),
            Val::Namespace(ns) => ns.borrow().get(key).cloned().unwrap_or(Val::Null),
            _ => Val::Null,
        }
    }
}

#[derive(Debug, Clone)]
enum Tok {
    Text(String),
    Expr(String),
    Stmt(String),
}

fn step_quote(quote: &mut Option<char>, esc: &mut bool, c: char) -> bool {
    if let Some(q) = *quote {
        if *esc {
            *esc = false;
        } else if c == '\\' {
            *esc = true;
        } else if c == q {
            *quote = None;
        }
        return true;
    }
    if c == '\'' || c == '"' {
        *quote = Some(c);
        return true;
    }
    false
}

fn find_tag_close(s: &str, close: &str) -> Option<usize> {
    let (mut quote, mut esc) = (None, false);
    let (cb, sb) = (close.as_bytes(), s.as_bytes());
    for (i, c) in s.char_indices() {
        if step_quote(&mut quote, &mut esc, c) {
            continue;
        }
        if i + cb.len() <= sb.len() && &sb[i..i + cb.len()] == cb {
            return Some(i);
        }
    }
    None
}

fn find_unquoted_char(s: &str, target: char) -> Option<usize> {
    let (mut quote, mut esc) = (None, false);
    for (i, c) in s.char_indices() {
        if !step_quote(&mut quote, &mut esc, c) && c == target {
            return Some(i);
        }
    }
    None
}

fn tokenize_template(tpl: &str) -> Vec<Tok> {
    let mut out = Vec::new();
    let mut i = 0;
    let bytes = tpl.as_bytes();
    let mut trim_next_text = false;
    while i < bytes.len() {
        let rest = &tpl[i..];
        let next_open = ["{{", "{%", "{#"]
            .iter()
            .filter_map(|tag| rest.find(tag).map(|p| (p, *tag)))
            .min_by_key(|(p, _)| *p);
        let Some((rel, tag)) = next_open else {
            let mut s = rest.to_string();
            if trim_next_text {
                s = s.trim_start().to_string();
            }
            if !s.is_empty() {
                out.push(Tok::Text(s));
            }
            break;
        };
        let close = match tag {
            "{{" => "}}",
            "{%" => "%}",
            _ => "#}",
        };
        let body_start = i + rel + 2;
        let Some(close_rel) = find_tag_close(&tpl[body_start..], close) else {
            out.push(Tok::Text(rest.to_string()));
            break;
        };
        let raw_inner = &tpl[body_start..body_start + close_rel];
        let trim_prev = raw_inner.starts_with('-');
        let trim_after = raw_inner.ends_with('-');
        let inner = raw_inner
            .strip_prefix('-')
            .unwrap_or(raw_inner)
            .strip_suffix('-')
            .unwrap_or_else(|| raw_inner.strip_prefix('-').unwrap_or(raw_inner))
            .trim()
            .to_string();

        let mut text_seg = tpl[i..i + rel].to_string();
        if trim_next_text {
            text_seg = text_seg.trim_start().to_string();
        }
        if trim_prev {
            text_seg = text_seg.trim_end().to_string();
        }
        if !text_seg.is_empty() {
            out.push(Tok::Text(text_seg));
        }
        match tag {
            "{{" => out.push(Tok::Expr(inner)),
            "{%" => out.push(Tok::Stmt(inner)),
            _ => {}
        }
        trim_next_text = trim_after;
        i = body_start + close_rel + 2;
    }
    out
}

fn unquote_str(s: &str) -> Option<String> {
    let q = s.chars().next()?;
    if (q != '\'' && q != '"') || !s.ends_with(q) || s.len() < 2 {
        return None;
    }
    let inner = &s[1..s.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some('\'') => out.push('\''),
                Some('"') => out.push('"'),
                Some(x) => out.push(x),
                None => {}
            }
        } else {
            out.push(c);
        }
    }
    Some(out)
}

fn split_top_level(s: &str, sep: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let (mut depth, mut quote, mut esc, mut start) = (0i32, None, false, 0);
    for (i, c) in s.char_indices() {
        if step_quote(&mut quote, &mut esc, c) {
            continue;
        }
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            _ if c == sep && depth == 0 => {
                parts.push(s[start..i].trim());
                start = i + c.len_utf8();
            }
            _ => {}
        }
    }
    parts.push(s[start..].trim());
    parts
}

fn find_top_keyword(s: &str, kw: &str) -> Option<usize> {
    let (mut depth, mut quote, mut esc) = (0i32, None, false);
    let (bytes, kw_bytes) = (s.as_bytes(), kw.as_bytes());
    for (i, c) in s.char_indices() {
        if step_quote(&mut quote, &mut esc, c) {
            continue;
        }
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            _ if depth == 0
                && i + kw_bytes.len() <= bytes.len()
                && &bytes[i..i + kw_bytes.len()] == kw_bytes =>
            {
                let left_ok =
                    i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
                let right_i = i + kw_bytes.len();
                let right_ok = right_i == bytes.len()
                    || !(bytes[right_i].is_ascii_alphanumeric() || bytes[right_i] == b'_');
                if left_ok && right_ok {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

fn eval_expr(raw: &str, env: &HashMap<String, Val>) -> Result<Val> {
    let s = raw.trim();
    if s.is_empty() {
        return Ok(Val::Null);
    }
    // Pipe filters at top level: expr | filter(args)
    let piped = split_top_level(s, '|');
    if piped.len() > 1 {
        let mut val = eval_expr(piped[0], env)?;
        for flt in &piped[1..] {
            val = apply_filter(val, flt, env)?;
        }
        return Ok(val);
    }
    // Ternary: a if cond else b
    if let Some(if_pos) = find_top_keyword(s, "if") {
        let after_if = &s[if_pos + 2..];
        if let Some(else_rel) = find_top_keyword(after_if, "else") {
            let cond = eval_expr(&after_if[..else_rel], env)?;
            return if cond.truthy() {
                eval_expr(&s[..if_pos], env)
            } else {
                eval_expr(&after_if[else_rel + 4..], env)
            };
        }
    }
    // Logical or / and / not
    if let Some(p) = find_top_keyword(s, "or") {
        let l = eval_expr(&s[..p], env)?;
        if l.truthy() {
            return Ok(l);
        }
        return eval_expr(&s[p + 2..], env);
    }
    if let Some(p) = find_top_keyword(s, "and") {
        let l = eval_expr(&s[..p], env)?;
        if !l.truthy() {
            return Ok(l);
        }
        return eval_expr(&s[p + 3..], env);
    }
    if let Some(rest) = s.strip_prefix("not ") {
        return Ok(Val::Bool(!eval_expr(rest, env)?.truthy()));
    }
    // Comparisons
    for op in ["==", "!=", "<=", ">=", "<", ">"] {
        if let Some(p) = find_top_op(s, op) {
            let l = eval_expr(&s[..p], env)?;
            let r = eval_expr(&s[p + op.len()..], env)?;
            let res = match op {
                "==" => l.eq_val(&r),
                "!=" => !l.eq_val(&r),
                "<" => cmp_val(&l, &r).is_some_and(|o| o.is_lt()),
                "<=" => cmp_val(&l, &r).is_some_and(|o| o.is_le()),
                ">" => cmp_val(&l, &r).is_some_and(|o| o.is_gt()),
                ">=" => cmp_val(&l, &r).is_some_and(|o| o.is_ge()),
                _ => false,
            };
            return Ok(Val::Bool(res));
        }
    }
    if let Some(p) = find_top_keyword(s, "is") {
        let l = eval_expr(&s[..p], env)?;
        let rhs = s[p + 2..].trim();
        let (neg, test) = match rhs.strip_prefix("not ") {
            Some(r) => (true, r.trim()),
            None => (false, rhs),
        };
        let ok = match test {
            "defined" => !matches!(l, Val::Null),
            "none" | "None" => matches!(l, Val::Null),
            "string" => matches!(l, Val::Str(_)),
            "iterable" => matches!(l, Val::List(_) | Val::Str(_)),
            _ => false,
        };
        return Ok(Val::Bool(if neg { !ok } else { ok }));
    }
    if let Some(p) = find_top_keyword(s, "not in") {
        let l = eval_expr(&s[..p], env)?;
        let r = eval_expr(&s[p + 6..], env)?;
        return Ok(Val::Bool(!contains_val(&r, &l)));
    }
    if let Some(p) = find_top_keyword(s, "in") {
        let l = eval_expr(&s[..p], env)?;
        let r = eval_expr(&s[p + 2..], env)?;
        return Ok(Val::Bool(contains_val(&r, &l)));
    }
    // String concat (+) / (~)
    for op in ['+', '~'] {
        let parts = split_top_level(s, op);
        if parts.len() > 1 {
            let vals: Vec<Val> = parts
                .iter()
                .map(|p| eval_expr(p, env))
                .collect::<Result<_>>()?;
            if op == '+' && vals.iter().all(|v| matches!(v, Val::Int(_))) {
                let sum: i64 = vals
                    .iter()
                    .map(|v| if let Val::Int(i) = v { *i } else { 0 })
                    .fold(0i64, i64::saturating_add);
                return Ok(Val::Int(sum));
            }
            let joined: String = vals.iter().map(Val::as_text).collect();
            return Ok(Val::Str(joined));
        }
    }
    // Parenthesized expr
    if s.starts_with('(') && s.ends_with(')') && matching_paren_depth(s, 0) == Some(s.len() - 1) {
        return eval_expr(&s[1..s.len() - 1], env);
    }
    // Literals
    if let Some(st) = unquote_str(s) {
        return Ok(Val::Str(st));
    }
    match s {
        "true" | "True" => return Ok(Val::Bool(true)),
        "false" | "False" => return Ok(Val::Bool(false)),
        "none" | "None" => return Ok(Val::Null),
        _ => {}
    }
    if let Ok(i) = s.parse::<i64>() {
        return Ok(Val::Int(i));
    }
    if s.starts_with('[') && s.ends_with(']') {
        let inner = s[1..s.len() - 1].trim();
        if inner.is_empty() {
            return Ok(Val::List(Vec::new()));
        }
        let items = split_top_level(inner, ',')
            .into_iter()
            .filter(|p| !p.is_empty())
            .map(|p| eval_expr(p, env))
            .collect::<Result<_>>()?;
        return Ok(Val::List(items));
    }
    // Function calls: namespace(...), raise_exception(...), range(...)
    if let Some(open) = s.find('(') {
        if s.ends_with(')') && !s[..open].contains('.') && !s[..open].contains('[') {
            let fname = s[..open].trim();
            let args_raw = s[open + 1..s.len() - 1].trim();
            if fname == "namespace" {
                let mut map = HashMap::new();
                for arg in split_top_level(args_raw, ',') {
                    if let Some((k, v)) = arg.split_once('=') {
                        map.insert(k.trim().to_string(), eval_expr(v, env)?);
                    }
                }
                return Ok(Val::Namespace(Rc::new(RefCell::new(map))));
            }
            if fname == "raise_exception" {
                let msg = eval_expr(args_raw, env)?.as_text();
                return Err(AirError::Config(format!("chat_template error: {msg}")));
            }
            if fname == "range" {
                let n = eval_expr(args_raw, env)?;
                if let Val::Int(count) = n {
                    return Ok(Val::List((0..count.max(0)).map(Val::Int).collect()));
                }
            }
        }
    }
    // Variable + postfix .attr / [idx] / .method(...)
    eval_postfix(s, env)
}

fn eval_postfix(s: &str, env: &HashMap<String, Val>) -> Result<Val> {
    let mut chars = s.char_indices().peekable();
    let mut ident_end = s.len();
    while let Some((i, c)) = chars.peek().copied() {
        if c == '.' || c == '[' || c == '(' {
            ident_end = i;
            break;
        }
        chars.next();
    }
    let root = s[..ident_end].trim();
    let mut cur = env.get(root).cloned().unwrap_or(Val::Null);
    let mut rest = &s[ident_end..];
    while !rest.is_empty() {
        if let Some(after_dot) = rest.strip_prefix('.') {
            let mut end = after_dot.len();
            for (i, c) in after_dot.char_indices() {
                if c == '.' || c == '[' || c == '(' {
                    end = i;
                    break;
                }
            }
            let attr = after_dot[..end].trim();
            let after_attr = &after_dot[end..];
            if let Some(call_rest) = after_attr.strip_prefix('(') {
                let close = matching_paren_depth(call_rest, 1).unwrap_or(call_rest.len());
                let arg_str = call_rest[..close].trim();
                let args: Vec<Val> = if arg_str.is_empty() {
                    Vec::new()
                } else {
                    split_top_level(arg_str, ',')
                        .into_iter()
                        .map(|a| eval_expr(a, env))
                        .collect::<Result<_>>()?
                };
                cur = apply_method(cur, attr, &args);
                rest = call_rest.get(close + 1..).unwrap_or("");
            } else {
                cur = cur.get_key(attr);
                rest = after_attr;
            }
        } else if let Some(after_br) = rest.strip_prefix('[') {
            let close = find_unquoted_char(after_br, ']').unwrap_or(after_br.len());
            let idx_raw = after_br[..close].trim();
            if let Some(colon) = find_unquoted_char(idx_raw, ':') {
                let (a, b) = (&idx_raw[..colon], &idx_raw[colon + 1..]);
                if let Val::List(list) = cur {
                    let len = list.len() as i64;
                    let start = if a.trim().is_empty() {
                        0
                    } else if let Val::Int(i) = eval_expr(a, env)? {
                        if i < 0 {
                            (len + i).max(0)
                        } else {
                            i.min(len)
                        }
                    } else {
                        0
                    } as usize;
                    let stop = if b.trim().is_empty() {
                        len
                    } else if let Val::Int(i) = eval_expr(b, env)? {
                        if i < 0 {
                            (len + i).max(0)
                        } else {
                            i.min(len)
                        }
                    } else {
                        len
                    } as usize;
                    cur = if start < stop {
                        Val::List(list[start..stop].to_vec())
                    } else {
                        Val::List(Vec::new())
                    };
                } else {
                    cur = Val::Null;
                }
            } else {
                let idx_val = eval_expr(idx_raw, env)?;
                cur = match (cur, idx_val) {
                    (Val::List(list), Val::Int(i)) => {
                        let resolved = if i < 0 { list.len() as i64 + i } else { i };
                        list.get(resolved as usize).cloned().unwrap_or(Val::Null)
                    }
                    (m, Val::Str(k)) => m.get_key(&k),
                    _ => Val::Null,
                };
            }
            rest = after_br.get(close + 1..).unwrap_or("");
        } else {
            break;
        }
    }
    Ok(cur)
}

fn matching_paren_depth(s: &str, mut depth: i32) -> Option<usize> {
    let (mut quote, mut esc) = (None, false);
    for (i, c) in s.char_indices() {
        if step_quote(&mut quote, &mut esc, c) {
            continue;
        }
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

fn find_top_op(s: &str, op: &str) -> Option<usize> {
    let (mut depth, mut quote, mut esc) = (0i32, None, false);
    let (b, ob) = (s.as_bytes(), op.as_bytes());
    for (i, c) in s.char_indices() {
        if step_quote(&mut quote, &mut esc, c) {
            continue;
        }
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            _ if depth == 0 && i + ob.len() <= b.len() && &b[i..i + ob.len()] == ob => {
                // avoid matching '=' inside '==' or '<='
                if op == "<" && b.get(i + 1) == Some(&b'=') {
                    continue;
                }
                if op == ">" && b.get(i + 1) == Some(&b'=') {
                    continue;
                }
                return Some(i);
            }
            _ => {}
        }
    }
    None
}

fn cmp_val(a: &Val, b: &Val) -> Option<std::cmp::Ordering> {
    match (a, b) {
        (Val::Int(x), Val::Int(y)) => Some(x.cmp(y)),
        (Val::Str(x), Val::Str(y)) => Some(x.cmp(y)),
        _ => None,
    }
}

fn contains_val(container: &Val, item: &Val) -> bool {
    match (container, item) {
        (Val::Str(hay), Val::Str(ndl)) => hay.contains(ndl.as_str()),
        (Val::List(list), x) => list.iter().any(|e| e.eq_val(x)),
        (Val::Map(m), Val::Str(k)) => m.iter().any(|(mk, _)| mk == k),
        _ => false,
    }
}

fn apply_method(val: Val, method: &str, args: &[Val]) -> Val {
    match (val, method) {
        (Val::Str(s), "strip") => Val::Str(s.trim().to_string()),
        (Val::Str(s), "lstrip") => Val::Str(s.trim_start().to_string()),
        (Val::Str(s), "rstrip") => Val::Str(s.trim_end().to_string()),
        (Val::Str(s), "lower") => Val::Str(s.to_lowercase()),
        (Val::Str(s), "upper") => Val::Str(s.to_uppercase()),
        (Val::Str(s), "startswith") => {
            Val::Bool(args.first().is_some_and(|a| s.starts_with(&a.as_text())))
        }
        (Val::Str(s), "endswith") => {
            Val::Bool(args.first().is_some_and(|a| s.ends_with(&a.as_text())))
        }
        (Val::Str(s), "replace") => {
            if args.len() >= 2 {
                Val::Str(s.replace(&args[0].as_text(), &args[1].as_text()))
            } else {
                Val::Str(s)
            }
        }
        (Val::Str(s), "split") => {
            let parts = match args.first() {
                Some(sep) => s
                    .split(&sep.as_text())
                    .map(|p| Val::Str(p.to_string()))
                    .collect(),
                None => s
                    .split_whitespace()
                    .map(|p| Val::Str(p.to_string()))
                    .collect(),
            };
            Val::List(parts)
        }
        (v, _) => v,
    }
}

fn apply_filter(val: Val, raw: &str, env: &HashMap<String, Val>) -> Result<Val> {
    let flt = raw.trim();
    let (name, args) = if let Some(open) = flt.find('(') {
        let close = flt.rfind(')').filter(|&c| c > open).unwrap_or(flt.len());
        if open + 1 > close {
            (flt, Vec::new())
        } else {
            let arg_str = flt[open + 1..close].trim();
            let a = if arg_str.is_empty() {
                Vec::new()
            } else {
                split_top_level(arg_str, ',')
                    .into_iter()
                    .map(|p| eval_expr(p, env))
                    .collect::<Result<_>>()?
            };
            (flt[..open].trim(), a)
        }
    } else {
        (flt, Vec::new())
    };
    Ok(match name {
        "trim" | "strip" => Val::Str(val.as_text().trim().to_string()),
        "lower" => Val::Str(val.as_text().to_lowercase()),
        "upper" => Val::Str(val.as_text().to_uppercase()),
        "length" => match val {
            Val::List(l) => Val::Int(l.len() as i64),
            Val::Str(s) => Val::Int(s.chars().count() as i64),
            Val::Map(m) => Val::Int(m.len() as i64),
            _ => Val::Int(0),
        },
        "replace" if args.len() >= 2 => Val::Str(
            val.as_text()
                .replace(&args[0].as_text(), &args[1].as_text()),
        ),
        "default" => {
            if matches!(val, Val::Null) {
                args.into_iter().next().unwrap_or(Val::Null)
            } else {
                val
            }
        }
        _ => val,
    })
}

fn find_matching_block(toks: &[Tok], start: usize, open_kw: &str, close_kw: &str) -> usize {
    let mut depth = 1usize;
    let mut i = start;
    while i < toks.len() {
        if let Tok::Stmt(s) = &toks[i] {
            let kw = s.split_whitespace().next().unwrap_or("");
            if kw == open_kw {
                depth += 1;
            } else if kw == close_kw {
                depth -= 1;
                if depth == 0 {
                    return i;
                }
            }
        }
        i += 1;
    }
    toks.len()
}

fn render_toks(toks: &[Tok], env: &mut HashMap<String, Val>, out: &mut String) -> Result<()> {
    let mut i = 0;
    while i < toks.len() {
        match &toks[i] {
            Tok::Text(t) => {
                out.push_str(t);
                i += 1;
            }
            Tok::Expr(e) => {
                out.push_str(&eval_expr(e, env)?.as_text());
                i += 1;
            }
            Tok::Stmt(st) => {
                if let Some(rest) = st.strip_prefix("set ") {
                    if let Some((lhs, rhs)) = rest.split_once('=') {
                        let lhs = lhs.trim();
                        let val = eval_expr(rhs, env)?;
                        if let Some((ns_name, field)) = lhs.split_once('.') {
                            if let Some(Val::Namespace(ns)) = env.get(ns_name.trim()) {
                                ns.borrow_mut().insert(field.trim().to_string(), val);
                            }
                        } else {
                            env.insert(lhs.to_string(), val);
                        }
                    }
                    i += 1;
                } else if let Some(if_cond) = st.strip_prefix("if ") {
                    let end_idx = find_matching_block(toks, i + 1, "if", "endif");
                    let mut branches: Vec<(Option<String>, usize, usize)> = Vec::new();
                    let mut cur_cond = Some(if_cond.trim().to_string());
                    let mut cur_start = i + 1;
                    let mut depth = 0usize;
                    for (j, tok) in toks.iter().enumerate().take(end_idx).skip(i + 1) {
                        if let Tok::Stmt(inner) = tok {
                            let kw = inner.split_whitespace().next().unwrap_or("");
                            if kw == "if" {
                                depth += 1;
                            } else if kw == "endif" {
                                depth = depth.saturating_sub(1);
                            } else if depth == 0 && kw == "elif" {
                                branches.push((cur_cond.take(), cur_start, j));
                                cur_cond = Some(inner[4..].trim().to_string());
                                cur_start = j + 1;
                            } else if depth == 0 && kw == "else" {
                                branches.push((cur_cond.take(), cur_start, j));
                                cur_cond = None;
                                cur_start = j + 1;
                            }
                        }
                    }
                    branches.push((cur_cond, cur_start, end_idx));
                    for (cond_opt, bs, be) in branches {
                        let take = match cond_opt {
                            Some(c) => eval_expr(&c, env)?.truthy(),
                            None => true,
                        };
                        if take {
                            render_toks(&toks[bs..be], env, out)?;
                            break;
                        }
                    }
                    i = end_idx + 1;
                } else if let Some(rest) = st.strip_prefix("for ") {
                    let end_idx = find_matching_block(toks, i + 1, "for", "endfor");
                    let Some((var_raw, iter_raw)) = rest.split_once(" in ") else {
                        i = end_idx + 1;
                        continue;
                    };
                    let var = var_raw.trim().to_string();
                    let items = match eval_expr(iter_raw, env)? {
                        Val::List(l) => l,
                        _ => Vec::new(),
                    };
                    let prev_var = env.get(&var).cloned();
                    let prev_loop = env.get("loop").cloned();
                    let len = items.len();
                    for (idx, item) in items.into_iter().enumerate() {
                        env.insert(var.clone(), item);
                        env.insert(
                            "loop".to_string(),
                            Val::Map(vec![
                                ("index".into(), Val::Int((idx + 1) as i64)),
                                ("index0".into(), Val::Int(idx as i64)),
                                ("first".into(), Val::Bool(idx == 0)),
                                ("last".into(), Val::Bool(idx + 1 == len)),
                                ("length".into(), Val::Int(len as i64)),
                                ("revindex".into(), Val::Int((len - idx) as i64)),
                            ]),
                        );
                        render_toks(&toks[i + 1..end_idx], env, out)?;
                    }
                    match prev_var {
                        Some(v) => {
                            env.insert(var, v);
                        }
                        None => {
                            env.remove(&var);
                        }
                    }
                    match prev_loop {
                        Some(v) => {
                            env.insert("loop".into(), v);
                        }
                        None => {
                            env.remove("loop");
                        }
                    }
                    i = end_idx + 1;
                } else {
                    i += 1;
                }
            }
        }
    }
    Ok(())
}

/// Renders a minimal HuggingFace Jinja2 `chat_template` string without external dependencies.
pub fn render_chat_template(
    template: &str,
    messages: &[ChatMessage],
    system_override: Option<&str>,
    add_generation_prompt: bool,
    bos_token: &str,
    eos_token: &str,
) -> Result<String> {
    let mut list = Vec::with_capacity(messages.len() + 1);
    let has_system = messages.first().is_some_and(|m| m.role == "system");
    if let Some(sys) = system_override {
        if !has_system {
            list.push(Val::Map(vec![
                ("role".into(), Val::Str("system".into())),
                ("content".into(), Val::Str(sys.to_string())),
            ]));
        }
    }
    for m in messages {
        list.push(Val::Map(vec![
            ("role".into(), Val::Str(m.role.clone())),
            ("content".into(), Val::Str(m.content.clone())),
        ]));
    }
    let mut env = HashMap::new();
    env.insert("messages".into(), Val::List(list));
    env.insert(
        "add_generation_prompt".into(),
        Val::Bool(add_generation_prompt),
    );
    env.insert("bos_token".into(), Val::Str(bos_token.to_string()));
    env.insert("eos_token".into(), Val::Str(eos_token.to_string()));
    if let Some(sys) = system_override {
        env.insert("system_message".into(), Val::Str(sys.to_string()));
    }
    let toks = tokenize_template(template);
    let mut out = String::new();
    render_toks(&toks, &mut env, &mut out)?;
    Ok(out)
}
