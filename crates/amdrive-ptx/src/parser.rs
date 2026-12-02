//! Recursive-descent PTX parser building a typed `PtxModule`.

use crate::ast::{
    GuardPred, Instruction, KernelEntry, KernelParam, Operand, PtxModule, PtxType, RegDecl,
    SharedDecl, Statement,
};
use crate::error::{PtxError, PtxResult};
use crate::lexer::{Token, TokenKind, tokenize};

const SPECIAL_REGS: &[&str] = &[
    "%tid.x",
    "%tid.y",
    "%tid.z",
    "%ntid.x",
    "%ntid.y",
    "%ntid.z",
    "%ctaid.x",
    "%ctaid.y",
    "%ctaid.z",
    "%nctaid.x",
    "%nctaid.y",
    "%nctaid.z",
    "%laneid",
    "%warpid",
    "%lanemask_eq",
    "%lanemask_lt",
];

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn peek_n(&self, n: usize) -> Option<&Token> {
        self.tokens.get(self.pos + n)
    }

    fn next(&mut self) -> Option<Token> {
        if self.pos < self.tokens.len() {
            let t = self.tokens[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn current_line(&self) -> usize {
        self.peek()
            .map(|t| t.line)
            .or_else(|| self.tokens.last().map(|t| t.line))
            .unwrap_or(1)
    }

    fn expect(&mut self, expected: &TokenKind) -> PtxResult<Token> {
        let line = self.current_line();
        match self.next() {
            Some(tok) if &tok.kind == expected => Ok(tok),
            Some(tok) => Err(PtxError::ParseError {
                line: tok.line,
                msg: format!("expected {expected:?}, found {:?}", tok.kind),
            }),
            None => Err(PtxError::ParseError {
                line,
                msg: format!("unexpected EOF; expected {expected:?}"),
            }),
        }
    }

    fn expect_ident(&mut self) -> PtxResult<(String, usize)> {
        let line = self.current_line();
        match self.next() {
            Some(Token {
                kind: TokenKind::Ident(s),
                line,
            }) => Ok((s, line)),
            Some(tok) => Err(PtxError::ParseError {
                line: tok.line,
                msg: format!("expected identifier, found {:?}", tok.kind),
            }),
            None => Err(PtxError::ParseError {
                line,
                msg: "unexpected EOF; expected identifier".to_string(),
            }),
        }
    }

    fn parse_module(&mut self) -> PtxResult<PtxModule> {
        let mut version_major = 0u32;
        let mut version_minor = 0u32;
        let mut target = String::new();
        let mut address_size = 64u32;
        let mut kernels = Vec::new();

        while let Some(tok) = self.peek().cloned() {
            match tok.kind {
                TokenKind::Directive(ref d) if d == ".version" => {
                    self.next();
                    let line = self.current_line();
                    match self.next() {
                        Some(Token {
                            kind: TokenKind::Float(v),
                            ..
                        }) => {
                            let s = format!("{v:.1}");
                            let mut parts = s.split('.');
                            version_major = parts.next().and_then(|p| p.parse().ok()).unwrap_or(0);
                            version_minor = parts.next().and_then(|p| p.parse().ok()).unwrap_or(0);
                        }
                        Some(other) => {
                            return Err(PtxError::ParseError {
                                line: other.line,
                                msg: format!("expected PTX version number, found {:?}", other.kind),
                            });
                        }
                        None => {
                            return Err(PtxError::ParseError {
                                line,
                                msg: "missing version after .version".to_string(),
                            });
                        }
                    }
                }
                TokenKind::Directive(ref d) if d == ".target" => {
                    self.next();
                    let (t, _) = self.expect_ident()?;
                    target = t;
                }
                TokenKind::Directive(ref d) if d == ".address_size" => {
                    self.next();
                    let line = self.current_line();
                    match self.next() {
                        Some(Token {
                            kind: TokenKind::Int(bits @ (32 | 64)),
                            ..
                        }) => address_size = bits as u32,
                        Some(other) => {
                            return Err(PtxError::ParseError {
                                line: other.line,
                                msg: format!("invalid .address_size {:?}", other.kind),
                            });
                        }
                        None => {
                            return Err(PtxError::ParseError {
                                line,
                                msg: "missing value after .address_size".to_string(),
                            });
                        }
                    }
                }
                TokenKind::Directive(ref d) if d == ".visible" || d == ".entry" => {
                    if d == ".visible" {
                        self.next();
                        match self.next() {
                            Some(Token {
                                kind: TokenKind::Directive(ref e),
                                ..
                            }) if e == ".entry" => {}
                            Some(other) => {
                                return Err(PtxError::ParseError {
                                    line: other.line,
                                    msg: format!(
                                        "expected .entry after .visible, found {:?}",
                                        other.kind
                                    ),
                                });
                            }
                            None => {
                                return Err(PtxError::ParseError {
                                    line: tok.line,
                                    msg: "unexpected EOF after .visible".to_string(),
                                });
                            }
                        }
                    } else {
                        self.next();
                    }
                    kernels.push(self.parse_kernel()?);
                }
                _ => {
                    return Err(PtxError::ParseError {
                        line: tok.line,
                        msg: format!("unexpected top-level token {:?}", tok.kind),
                    });
                }
            }
        }

        if version_major == 0 {
            return Err(PtxError::SemanticError {
                msg: "missing required `.version` directive".to_string(),
            });
        }
        if target.is_empty() {
            return Err(PtxError::SemanticError {
                msg: "missing required `.target` directive".to_string(),
            });
        }

        Ok(PtxModule {
            version_major,
            version_minor,
            target,
            address_size,
            kernels,
        })
    }

    fn parse_kernel(&mut self) -> PtxResult<KernelEntry> {
        let (name, _) = self.expect_ident()?;
        self.expect(&TokenKind::LParen)?;
        let mut params = Vec::new();
        while !matches!(self.peek().map(|t| &t.kind), Some(TokenKind::RParen) | None) {
            let line = self.current_line();
            match self.next() {
                Some(Token {
                    kind: TokenKind::Directive(ref d),
                    ..
                }) if d == ".param" => {}
                Some(other) => {
                    return Err(PtxError::ParseError {
                        line: other.line,
                        msg: format!(
                            "expected .param in kernel signature, found {:?}",
                            other.kind
                        ),
                    });
                }
                None => {
                    return Err(PtxError::ParseError {
                        line,
                        msg: "unexpected EOF in parameter list".to_string(),
                    });
                }
            }
            let ty_tok = self.next().ok_or_else(|| PtxError::ParseError {
                line,
                msg: "missing parameter type".to_string(),
            })?;
            let ty = match &ty_tok.kind {
                TokenKind::Directive(d) => {
                    PtxType::from_directive(d).ok_or_else(|| PtxError::ParseError {
                        line: ty_tok.line,
                        msg: format!("unsupported parameter type `{d}`"),
                    })?
                }
                other => {
                    return Err(PtxError::ParseError {
                        line: ty_tok.line,
                        msg: format!("expected type directive, found {other:?}"),
                    });
                }
            };
            let (param_name, _) = self.expect_ident()?;
            params.push(KernelParam {
                ty,
                name: param_name,
            });
            if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Comma)) {
                self.next();
            }
        }
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::LBrace)?;

        let mut body = Vec::new();
        while !matches!(self.peek().map(|t| &t.kind), Some(TokenKind::RBrace) | None) {
            body.push(self.parse_statement()?);
        }
        self.expect(&TokenKind::RBrace)?;

        Ok(KernelEntry { name, params, body })
    }

    fn parse_statement(&mut self) -> PtxResult<Statement> {
        let tok = self.peek().cloned().ok_or_else(|| PtxError::ParseError {
            line: self.current_line(),
            msg: "unexpected EOF inside kernel body".to_string(),
        })?;

        // Register declaration: .reg .u32 %r<8>;
        if let TokenKind::Directive(ref d) = tok.kind {
            if d == ".reg" {
                self.next();
                let ty_tok = self.next().ok_or_else(|| PtxError::ParseError {
                    line: tok.line,
                    msg: "missing type after .reg".to_string(),
                })?;
                let ty = match &ty_tok.kind {
                    TokenKind::Directive(td) => {
                        PtxType::from_directive(td).ok_or_else(|| PtxError::ParseError {
                            line: ty_tok.line,
                            msg: format!("unsupported register type `{td}`"),
                        })?
                    }
                    other => {
                        return Err(PtxError::ParseError {
                            line: ty_tok.line,
                            msg: format!("expected type directive after .reg, found {other:?}"),
                        });
                    }
                };
                let (prefix, _) = self.expect_ident()?;
                let count = if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LAngle)) {
                    self.next();
                    let n = match self.next() {
                        Some(Token {
                            kind: TokenKind::Int(v),
                            ..
                        }) if v > 0 => v as u32,
                        Some(other) => {
                            return Err(PtxError::ParseError {
                                line: other.line,
                                msg: format!("invalid register count {:?}", other.kind),
                            });
                        }
                        None => {
                            return Err(PtxError::ParseError {
                                line: tok.line,
                                msg: "missing register count".to_string(),
                            });
                        }
                    };
                    self.expect(&TokenKind::RAngle)?;
                    Some(n)
                } else {
                    None
                };
                self.expect(&TokenKind::Semicolon)?;
                return Ok(Statement::RegDecl(RegDecl { ty, prefix, count }));
            }
            if d == ".shared" {
                self.next();
                let mut align = 4u32;
                if matches!(
                    self.peek().map(|t| &t.kind),
                    Some(TokenKind::Directive(ad)) if ad == ".align"
                ) {
                    self.next();
                    match self.next() {
                        Some(Token {
                            kind: TokenKind::Int(v),
                            ..
                        }) if v > 0 && (v as u32).is_power_of_two() => align = v as u32,
                        Some(other) => {
                            return Err(PtxError::ParseError {
                                line: other.line,
                                msg: format!("invalid .shared .align value {:?}", other.kind),
                            });
                        }
                        None => {
                            return Err(PtxError::ParseError {
                                line: tok.line,
                                msg: "missing value after .align".to_string(),
                            });
                        }
                    }
                }
                let ty_tok = self.next().ok_or_else(|| PtxError::ParseError {
                    line: tok.line,
                    msg: "missing type in .shared declaration".to_string(),
                })?;
                let ty = match &ty_tok.kind {
                    TokenKind::Directive(td) => {
                        PtxType::from_directive(td).ok_or_else(|| PtxError::ParseError {
                            line: ty_tok.line,
                            msg: format!("unsupported .shared type `{td}`"),
                        })?
                    }
                    other => {
                        return Err(PtxError::ParseError {
                            line: ty_tok.line,
                            msg: format!("expected type directive in .shared, found {other:?}"),
                        });
                    }
                };
                let (name, _) = self.expect_ident()?;
                let count = if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LBracket)) {
                    self.next();
                    let n = match self.next() {
                        Some(Token {
                            kind: TokenKind::Int(v),
                            ..
                        }) if v > 0 => v as u32,
                        Some(other) => {
                            return Err(PtxError::ParseError {
                                line: other.line,
                                msg: format!("invalid .shared array length {:?}", other.kind),
                            });
                        }
                        None => {
                            return Err(PtxError::ParseError {
                                line: tok.line,
                                msg: "missing .shared array length".to_string(),
                            });
                        }
                    };
                    self.expect(&TokenKind::RBracket)?;
                    n
                } else {
                    1
                };
                self.expect(&TokenKind::Semicolon)?;
                return Ok(Statement::SharedDecl(SharedDecl {
                    align: align.max(ty.byte_size()),
                    ty,
                    name,
                    count,
                }));
            }
            return Err(PtxError::UnsupportedInstruction {
                line: tok.line,
                opcode: d.clone(),
            });
        }

        // Label: IDENT ':'
        if matches!(tok.kind, TokenKind::Ident(_))
            && matches!(self.peek_n(1).map(|t| &t.kind), Some(TokenKind::Colon))
        {
            let (label, _) = self.expect_ident()?;
            self.expect(&TokenKind::Colon)?;
            return Ok(Statement::Label(label));
        }

        // Optional predicate guard: @%p1 or @!%p1
        let guard = if matches!(tok.kind, TokenKind::At) {
            self.next();
            let negated = if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Bang)) {
                self.next();
                true
            } else {
                false
            };
            let (reg, _) = self.expect_ident()?;
            Some(GuardPred { negated, reg })
        } else {
            None
        };

        let (opcode, line) = self.expect_ident()?;
        let mut modifiers = Vec::new();
        while let Some(Token {
            kind: TokenKind::Directive(m),
            ..
        }) = self.peek().cloned()
        {
            self.next();
            // Split chained modifiers like `.lo.s32` into `[".lo", ".s32"]`.
            for part in m.split('.').filter(|p| !p.is_empty()) {
                modifiers.push(format!(".{part}"));
            }
        }

        let mut operands = Vec::new();
        while !matches!(
            self.peek().map(|t| &t.kind),
            Some(TokenKind::Semicolon) | None
        ) {
            operands.push(self.parse_operand()?);
            if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Comma)) {
                self.next();
            }
        }
        self.expect(&TokenKind::Semicolon)?;

        Ok(Statement::Inst(Instruction {
            line,
            guard,
            opcode,
            modifiers,
            operands,
        }))
    }

    fn parse_operand(&mut self) -> PtxResult<Operand> {
        let tok = self.next().ok_or_else(|| PtxError::ParseError {
            line: self.current_line(),
            msg: "unexpected EOF while parsing operand".to_string(),
        })?;
        match tok.kind {
            TokenKind::LBracket => {
                let (base, _) = self.expect_ident()?;
                let offset = if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Plus)) {
                    self.next();
                    match self.next() {
                        Some(Token {
                            kind: TokenKind::Int(v),
                            ..
                        }) => v,
                        Some(other) => {
                            return Err(PtxError::ParseError {
                                line: other.line,
                                msg: format!("expected integer offset, found {:?}", other.kind),
                            });
                        }
                        None => {
                            return Err(PtxError::ParseError {
                                line: tok.line,
                                msg: "missing address offset".to_string(),
                            });
                        }
                    }
                } else {
                    0
                };
                self.expect(&TokenKind::RBracket)?;
                Ok(Operand::Address { base, offset })
            }
            TokenKind::Ident(s) => {
                if SPECIAL_REGS.contains(&s.as_str()) {
                    Ok(Operand::SpecialReg(s))
                } else if s.starts_with('%') {
                    Ok(Operand::Reg(s))
                } else {
                    Ok(Operand::Symbol(s))
                }
            }
            TokenKind::Int(v) => Ok(Operand::IntLit(v)),
            TokenKind::Float(v) => Ok(Operand::FloatLit(v)),
            other => Err(PtxError::ParseError {
                line: tok.line,
                msg: format!("unexpected operand token {other:?}"),
            }),
        }
    }
}

/// Parses a PTX source string into a `PtxModule`.
pub fn parse_ptx(src: &str) -> PtxResult<PtxModule> {
    let tokens = tokenize(src)?;
    let mut parser = Parser::new(tokens);
    parser.parse_module()
}
