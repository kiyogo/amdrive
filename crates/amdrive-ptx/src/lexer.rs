//! PTX tokenizer preserving line numbers for clear diagnostics.

use crate::error::{PtxError, PtxResult};

#[derive(Clone, Debug, PartialEq)]
pub enum TokenKind {
    Directive(String), // .version, .target, .u32, ...
    Ident(String),     // vector_add_i32, add, BB0_1, %r1, %tid.x
    Int(i64),
    Float(f64),
    StrLit(String),
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    LAngle,
    RAngle,
    Comma,
    Semicolon,
    Colon,
    Plus,
    Minus,
    At,
    Bang,
    Pipe,
    Eq,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub line: usize,
}

pub fn tokenize(src: &str) -> PtxResult<Vec<Token>> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut tokens = Vec::new();

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment //
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment /* ... */
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            let start_line = line;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'\n' {
                    line += 1;
                }
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err(PtxError::LexError {
                    line: start_line,
                    msg: "unterminated block comment".to_string(),
                });
            }
            continue;
        }

        // String literals (used by .pragma / .file)
        if b == b'"' {
            let start_line = line;
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'\n' {
                    line += 1;
                }
                i += 1;
            }
            if i >= bytes.len() {
                return Err(PtxError::LexError {
                    line: start_line,
                    msg: "unterminated string literal".to_string(),
                });
            }
            let text = &src[start..i];
            i += 1;
            tokens.push(Token {
                kind: TokenKind::StrLit(text.to_string()),
                line: start_line,
            });
            continue;
        }

        let single = match b {
            b'(' => Some(TokenKind::LParen),
            b')' => Some(TokenKind::RParen),
            b'{' => Some(TokenKind::LBrace),
            b'}' => Some(TokenKind::RBrace),
            b'[' => Some(TokenKind::LBracket),
            b']' => Some(TokenKind::RBracket),
            b'<' => Some(TokenKind::LAngle),
            b'>' => Some(TokenKind::RAngle),
            b',' => Some(TokenKind::Comma),
            b';' => Some(TokenKind::Semicolon),
            b':' => Some(TokenKind::Colon),
            b'+' => Some(TokenKind::Plus),
            b'@' => Some(TokenKind::At),
            b'!' => Some(TokenKind::Bang),
            b'|' => Some(TokenKind::Pipe),
            b'=' => Some(TokenKind::Eq),
            _ => None,
        };
        if let Some(kind) = single {
            tokens.push(Token { kind, line });
            i += 1;
            continue;
        }

        // Directives starting with '.'
        if b == b'.' {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.')
            {
                i += 1;
            }
            let text = &src[start..i];
            tokens.push(Token {
                kind: TokenKind::Directive(text.to_string()),
                line,
            });
            continue;
        }

        // Numbers (decimal, hex 0x..., IEEE hex float 0f.../0d..., scientific float 1e-5)
        if b.is_ascii_digit() || (b == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit())
        {
            let start = i;
            if b == b'-' {
                i += 1;
            }
            // PTX IEEE-754 single-precision hex float: 0f3F800000 / 0F3F800000
            if i + 1 < bytes.len() && bytes[i] == b'0' && matches!(bytes[i + 1], b'f' | b'F') {
                i += 2;
                let hex_start = i;
                while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                    i += 1;
                }
                let bits = u32::from_str_radix(&src[hex_start..i], 16).map_err(|_| {
                    PtxError::LexError {
                        line,
                        msg: format!("invalid f32 hex literal `{}`", &src[start..i]),
                    }
                })?;
                let v = f64::from(f32::from_bits(bits));
                tokens.push(Token {
                    kind: TokenKind::Float(if b == b'-' { -v } else { v }),
                    line,
                });
                continue;
            }
            // PTX IEEE-754 double-precision hex float: 0d3FF0000000000000 / 0D...
            if i + 1 < bytes.len() && bytes[i] == b'0' && matches!(bytes[i + 1], b'd' | b'D') {
                i += 2;
                let hex_start = i;
                while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                    i += 1;
                }
                let bits = u64::from_str_radix(&src[hex_start..i], 16).map_err(|_| {
                    PtxError::LexError {
                        line,
                        msg: format!("invalid f64 hex literal `{}`", &src[start..i]),
                    }
                })?;
                let v = f64::from_bits(bits);
                tokens.push(Token {
                    kind: TokenKind::Float(if b == b'-' { -v } else { v }),
                    line,
                });
                continue;
            }
            let mut is_float = false;
            if i + 1 < bytes.len() && bytes[i] == b'0' && matches!(bytes[i + 1], b'x' | b'X') {
                i += 2;
                while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                    i += 1;
                }
                let raw = &src[start..i];
                if i < bytes.len() && matches!(bytes[i], b'u' | b'U') {
                    i += 1;
                }
                let clean = raw.trim_start_matches('-');
                let mag = u64::from_str_radix(&clean[2..], 16).map_err(|_| PtxError::LexError {
                    line,
                    msg: format!("invalid hex literal `{raw}`"),
                })?;
                let val = if raw.starts_with('-') {
                    -(mag as i64)
                } else {
                    mag as i64
                };
                tokens.push(Token {
                    kind: TokenKind::Int(val),
                    line,
                });
                continue;
            }
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'.' {
                is_float = true;
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
                is_float = true;
                i += 1;
                if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
                    i += 1;
                }
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let raw = &src[start..i];
            if !is_float && i < bytes.len() && matches!(bytes[i], b'u' | b'U') {
                i += 1;
            }
            if is_float {
                let v = raw.parse::<f64>().map_err(|_| PtxError::LexError {
                    line,
                    msg: format!("invalid float literal `{raw}`"),
                })?;
                tokens.push(Token {
                    kind: TokenKind::Float(v),
                    line,
                });
            } else {
                let v = if let Ok(sv) = raw.parse::<i64>() {
                    sv
                } else if let Ok(uv) = raw.parse::<u64>() {
                    uv as i64
                } else {
                    return Err(PtxError::LexError {
                        line,
                        msg: format!("invalid integer literal `{raw}`"),
                    });
                };
                tokens.push(Token {
                    kind: TokenKind::Int(v),
                    line,
                });
            }
            continue;
        }
        if b == b'-' {
            tokens.push(Token {
                kind: TokenKind::Minus,
                line,
            });
            i += 1;
            continue;
        }

        // Identifiers, registers (%r1, %tid.x), symbols ($L__BB0_1)
        if b.is_ascii_alphabetic() || matches!(b, b'_' | b'%' | b'$') {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'$'))
            {
                i += 1;
            }
            // Allow single field access on special registers like %tid.x, %ctaid.y, %ntid.x
            if bytes[start] == b'%'
                && i + 1 < bytes.len()
                && bytes[i] == b'.'
                && bytes[i + 1].is_ascii_alphabetic()
            {
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
                    i += 1;
                }
            }
            let text = &src[start..i];
            tokens.push(Token {
                kind: TokenKind::Ident(text.to_string()),
                line,
            });
            continue;
        }

        return Err(PtxError::LexError {
            line,
            msg: format!("unexpected character `{}`", b as char),
        });
    }

    Ok(tokens)
}
