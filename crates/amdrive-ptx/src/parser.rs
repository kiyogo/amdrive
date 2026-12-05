//! Recursive-descent PTX parser building a typed `PtxModule`.

use crate::ast::{
    CallStmt, DeviceFunc, ExternFuncDecl, GlobalSpace, GuardPred, Instruction, KernelEntry,
    KernelParam, LocalDecl, Operand, ParamDecl, PtxGlobal, PtxModule, PtxType, RegDecl, SharedDecl,
    Statement, Visibility,
};
use crate::error::{PtxError, PtxResult};
use crate::lexer::{Token, TokenKind, tokenize};
use std::collections::{BTreeMap, BTreeSet};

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
    "%lanemask_le",
    "%lanemask_gt",
    "%lanemask_ge",
    "%globaltimer",
];

enum ParsedFunc {
    Def(DeviceFunc),
    Extern(ExternFuncDecl),
}

struct BlockScope {
    id: u32,
    reg_renames: BTreeMap<String, String>,
    param_renames: BTreeMap<String, String>,
}

fn lookup_reg_rename<'a>(scopes: &'a [BlockScope], name: &str) -> Option<&'a str> {
    scopes
        .iter()
        .rev()
        .find_map(|s| s.reg_renames.get(name).map(String::as_str))
}

fn lookup_param_rename<'a>(scopes: &'a [BlockScope], name: &str) -> Option<&'a str> {
    scopes
        .iter()
        .rev()
        .find_map(|s| s.param_renames.get(name).map(String::as_str))
}

fn resolve_scoped_operand(op: Operand, scopes: &[BlockScope]) -> Operand {
    match op {
        Operand::Reg(ref r) => {
            if let Some(mapped) = lookup_reg_rename(scopes, r) {
                Operand::Reg(mapped.to_string())
            } else {
                op
            }
        }
        Operand::Symbol(ref s) => {
            if let Some(mapped) = lookup_reg_rename(scopes, s) {
                Operand::Reg(mapped.to_string())
            } else if let Some(pm) = lookup_param_rename(scopes, s) {
                Operand::Symbol(pm.to_string())
            } else {
                op
            }
        }
        Operand::Address { base, offset } => {
            let new_base = if let Some(mapped) = lookup_reg_rename(scopes, &base) {
                mapped.to_string()
            } else if let Some(pm) = lookup_param_rename(scopes, &base) {
                pm.to_string()
            } else {
                base
            };
            Operand::Address {
                base: new_base,
                offset,
            }
        }
        Operand::Vector(elems) => Operand::Vector(
            elems
                .into_iter()
                .map(|e| resolve_scoped_operand(e, scopes))
                .collect(),
        ),
        Operand::PairedDst { val, pred } => Operand::PairedDst {
            val: lookup_reg_rename(scopes, &val)
                .map(str::to_string)
                .unwrap_or(val),
            pred: lookup_reg_rename(scopes, &pred)
                .map(str::to_string)
                .unwrap_or(pred),
        },
        Operand::NegPred(inner) => {
            Operand::NegPred(Box::new(resolve_scoped_operand(*inner, scopes)))
        }
        other => other,
    }
}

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
        let mut globals = Vec::new();
        let mut extern_funcs = Vec::new();
        let mut functions = Vec::new();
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
                    // Optional target qualifiers like `, texmode_independent`
                    while matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Comma)) {
                        self.next();
                        let _ = self.next();
                    }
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
                TokenKind::Directive(ref d) if d == ".file" => {
                    // Benign debug source file metadata emitted by nvcc: `.file 1 "foo.cu"`
                    self.next();
                    while let Some(t) = self.peek() {
                        if matches!(t.kind, TokenKind::Directive(_)) {
                            break;
                        }
                        self.next();
                    }
                }
                TokenKind::Directive(ref d) if d == ".pragma" => {
                    self.next();
                    while let Some(t) = self.next() {
                        if t.kind == TokenKind::Semicolon {
                            break;
                        }
                    }
                }
                TokenKind::Directive(ref d)
                    if matches!(
                        d.as_str(),
                        ".visible"
                            | ".weak"
                            | ".extern"
                            | ".entry"
                            | ".func"
                            | ".global"
                            | ".const"
                            | ".shared"
                    ) =>
                {
                    let mut visibility = Visibility::Default;
                    while let Some(Token {
                        kind: TokenKind::Directive(ref kw),
                        ..
                    }) = self.peek().cloned()
                    {
                        match kw.as_str() {
                            ".visible" => {
                                visibility = Visibility::Visible;
                                self.next();
                            }
                            ".weak" => {
                                visibility = Visibility::Weak;
                                self.next();
                            }
                            ".extern" => {
                                visibility = Visibility::Extern;
                                self.next();
                            }
                            _ => break,
                        }
                    }
                    let next_tok = self.next().ok_or_else(|| PtxError::ParseError {
                        line: tok.line,
                        msg: format!("unexpected EOF after {d}"),
                    })?;
                    match next_tok.kind {
                        TokenKind::Directive(ref e) if e == ".entry" => {
                            kernels.push(self.parse_kernel()?);
                        }
                        TokenKind::Directive(ref e) if e == ".func" => {
                            match self.parse_func_or_extern(visibility == Visibility::Extern)? {
                                ParsedFunc::Def(f) => functions.push(f),
                                ParsedFunc::Extern(ef) => extern_funcs.push(ef),
                            }
                        }
                        TokenKind::Directive(ref e) if e == ".global" => {
                            globals.push(self.parse_global_decl(
                                GlobalSpace::Global,
                                visibility,
                                next_tok.line,
                            )?);
                        }
                        TokenKind::Directive(ref e) if e == ".const" => {
                            globals.push(self.parse_global_decl(
                                GlobalSpace::Const,
                                visibility,
                                next_tok.line,
                            )?);
                        }
                        TokenKind::Directive(ref e) if e == ".shared" => {
                            globals.push(self.parse_global_decl(
                                GlobalSpace::Shared,
                                visibility,
                                next_tok.line,
                            )?);
                        }
                        other => {
                            return Err(PtxError::ParseError {
                                line: next_tok.line,
                                msg: format!(
                                    "expected .entry, .func, .global, .const, or .shared, found {other:?}"
                                ),
                            });
                        }
                    }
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

        let mut module = PtxModule {
            version_major,
            version_minor,
            target,
            address_size,
            globals,
            extern_funcs,
            functions,
            kernels,
        };
        if !module.functions.is_empty()
            || module
                .kernels
                .iter()
                .any(|k| k.body.iter().any(|s| matches!(s, Statement::Call(_))))
        {
            inline_all_device_functions(&mut module)?;
        }
        Ok(module)
    }

    fn parse_param_list(&mut self, allow_reg: bool) -> PtxResult<Vec<KernelParam>> {
        self.expect(&TokenKind::LParen)?;
        let mut params = Vec::new();
        while !matches!(self.peek().map(|t| &t.kind), Some(TokenKind::RParen) | None) {
            let line = self.current_line();
            match self.next() {
                Some(Token {
                    kind: TokenKind::Directive(ref d),
                    ..
                }) if d == ".param" || (allow_reg && d == ".reg") => {}
                Some(other) => {
                    return Err(PtxError::ParseError {
                        line: other.line,
                        msg: format!("expected .param in signature, found {:?}", other.kind),
                    });
                }
                None => {
                    return Err(PtxError::ParseError {
                        line,
                        msg: "unexpected EOF in parameter list".to_string(),
                    });
                }
            }
            // Optional `.align N` inside parameter declaration
            let mut align = 0u32;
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
                            msg: format!("invalid parameter .align value {:?}", other.kind),
                        });
                    }
                    None => {
                        return Err(PtxError::ParseError {
                            line,
                            msg: "missing value after .align".to_string(),
                        });
                    }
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
            let array_len = if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LBracket)) {
                self.next();
                let n = match self.next() {
                    Some(Token {
                        kind: TokenKind::Int(v),
                        ..
                    }) if v > 0 => v as u32,
                    Some(other) => {
                        return Err(PtxError::ParseError {
                            line: other.line,
                            msg: format!("invalid parameter array length {:?}", other.kind),
                        });
                    }
                    None => {
                        return Err(PtxError::ParseError {
                            line,
                            msg: "missing parameter array length".to_string(),
                        });
                    }
                };
                self.expect(&TokenKind::RBracket)?;
                Some(n)
            } else {
                None
            };
            params.push(KernelParam {
                ty,
                name: param_name,
                align: align.max(ty.byte_size()),
                array_len,
            });
            if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Comma)) {
                self.next();
            }
        }
        self.expect(&TokenKind::RParen)?;
        Ok(params)
    }

    fn skip_performance_directives(&mut self) {
        while let Some(Token {
            kind: TokenKind::Directive(d),
            ..
        }) = self.peek().cloned()
        {
            if matches!(
                d.as_str(),
                ".maxntid" | ".reqntid" | ".minnctapersm" | ".maxnreg"
            ) {
                self.next();
                while let Some(t) = self.peek() {
                    if matches!(t.kind, TokenKind::Int(_) | TokenKind::Comma) {
                        self.next();
                    } else {
                        break;
                    }
                }
            } else if d == ".noreturn" {
                self.next();
            } else {
                break;
            }
        }
    }

    fn parse_func_or_extern(&mut self, is_extern: bool) -> PtxResult<ParsedFunc> {
        let ret_params = if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LParen)) {
            self.parse_param_list(true)?
        } else {
            Vec::new()
        };
        let (name, _) = self.expect_ident()?;
        let params = self.parse_param_list(true)?;
        self.skip_performance_directives();
        if is_extern || matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Semicolon)) {
            self.expect(&TokenKind::Semicolon)?;
            return Ok(ParsedFunc::Extern(ExternFuncDecl {
                name,
                ret_params,
                params,
            }));
        }
        self.expect(&TokenKind::LBrace)?;
        let body = self.parse_block_body("device function")?;
        Ok(ParsedFunc::Def(DeviceFunc {
            name,
            ret_params,
            params,
            body,
        }))
    }

    fn push_init_scalar(
        &mut self,
        ty: PtxType,
        out: &mut Vec<u8>,
        start_line: usize,
    ) -> PtxResult<()> {
        let neg = if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Minus)) {
            self.next();
            true
        } else {
            false
        };
        let tok = self.next().ok_or_else(|| PtxError::ParseError {
            line: start_line,
            msg: "unexpected EOF in global initializer".to_string(),
        })?;
        match tok.kind {
            TokenKind::Int(v) => {
                let val = if neg { v.wrapping_neg() } else { v };
                match ty.byte_size() {
                    1 => out.push(val as u8),
                    2 => {
                        out.extend_from_slice(&(val as u16).to_le_bytes());
                    }
                    4 => {
                        if ty == PtxType::F32 {
                            out.extend_from_slice(&(val as f32).to_bits().to_le_bytes());
                        } else {
                            out.extend_from_slice(&(val as u32).to_le_bytes());
                        }
                    }
                    8 => {
                        if ty == PtxType::F64 {
                            out.extend_from_slice(&(val as f64).to_bits().to_le_bytes());
                        } else {
                            out.extend_from_slice(&(val as u64).to_le_bytes());
                        }
                    }
                    _ => unreachable!(),
                }
            }
            TokenKind::Float(fv) => {
                let v = if neg { -fv } else { fv };
                match ty.byte_size() {
                    4 => out.extend_from_slice(&(v as f32).to_bits().to_le_bytes()),
                    8 => out.extend_from_slice(&v.to_bits().to_le_bytes()),
                    _ => {
                        return Err(PtxError::ParseError {
                            line: tok.line,
                            msg: format!("float initializer incompatible with {ty:?}"),
                        });
                    }
                }
            }
            other => {
                return Err(PtxError::ParseError {
                    line: tok.line,
                    msg: format!("unexpected token {other:?} in global initializer"),
                });
            }
        }
        Ok(())
    }

    fn parse_init_list(
        &mut self,
        ty: PtxType,
        out: &mut Vec<u8>,
        start_line: usize,
    ) -> PtxResult<()> {
        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LBrace)) {
            self.next();
            while !matches!(self.peek().map(|t| &t.kind), Some(TokenKind::RBrace) | None) {
                self.parse_init_list(ty, out, start_line)?;
                if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Comma)) {
                    self.next();
                }
            }
            self.expect(&TokenKind::RBrace)?;
        } else {
            self.push_init_scalar(ty, out, start_line)?;
        }
        Ok(())
    }

    fn parse_global_decl(
        &mut self,
        space: GlobalSpace,
        visibility: Visibility,
        start_line: usize,
    ) -> PtxResult<PtxGlobal> {
        let mut align = 0u32;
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
                        msg: format!("invalid global .align value {:?}", other.kind),
                    });
                }
                None => {
                    return Err(PtxError::ParseError {
                        line: start_line,
                        msg: "missing value after .align".to_string(),
                    });
                }
            }
        }
        let ty_tok = self.next().ok_or_else(|| PtxError::ParseError {
            line: start_line,
            msg: "missing type in global declaration".to_string(),
        })?;
        let ty = match &ty_tok.kind {
            TokenKind::Directive(td) => {
                PtxType::from_directive(td).ok_or_else(|| PtxError::ParseError {
                    line: ty_tok.line,
                    msg: format!("unsupported global type `{td}`"),
                })?
            }
            other => {
                return Err(PtxError::ParseError {
                    line: ty_tok.line,
                    msg: format!("expected type directive in global declaration, found {other:?}"),
                });
            }
        };
        let (name, _) = self.expect_ident()?;
        let mut elem_count = if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LBracket)) {
            self.next();
            if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::RBracket)) {
                self.next();
                None
            } else {
                let n = match self.next() {
                    Some(Token {
                        kind: TokenKind::Int(v),
                        ..
                    }) if v > 0 => v as u32,
                    Some(other) => {
                        return Err(PtxError::ParseError {
                            line: other.line,
                            msg: format!("invalid global array length {:?}", other.kind),
                        });
                    }
                    None => {
                        return Err(PtxError::ParseError {
                            line: start_line,
                            msg: "missing global array length".to_string(),
                        });
                    }
                };
                self.expect(&TokenKind::RBracket)?;
                Some(n)
            }
        } else {
            Some(1)
        };

        let is_extern = visibility == Visibility::Extern;
        let mut init_bytes = Vec::new();
        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Eq)) {
            if is_extern || space == GlobalSpace::Shared {
                return Err(PtxError::ParseError {
                    line: self.current_line(),
                    msg: format!("cannot initialize .extern or .shared global `{name}`"),
                });
            }
            self.next();
            self.parse_init_list(ty, &mut init_bytes, start_line)?;
            if elem_count.is_none() {
                let cnt = (init_bytes.len() as u32).div_ceil(ty.byte_size());
                elem_count = Some(cnt);
            }
        }
        self.expect(&TokenKind::Semicolon)?;

        let byte_size = match elem_count {
            Some(cnt) => cnt.saturating_mul(ty.byte_size()),
            None => 0,
        };
        if !init_bytes.is_empty() {
            if init_bytes.len() > byte_size as usize {
                return Err(PtxError::ParseError {
                    line: start_line,
                    msg: format!(
                        "initializer for `{name}` ({} bytes) exceeds declared size ({byte_size} bytes)",
                        init_bytes.len()
                    ),
                });
            }
            init_bytes.resize(byte_size as usize, 0);
        } else if !is_extern && space != GlobalSpace::Shared && byte_size > 0 {
            init_bytes.resize(byte_size as usize, 0);
        }

        Ok(PtxGlobal {
            name,
            space,
            visibility,
            align: align.max(ty.byte_size()),
            ty,
            elem_count,
            byte_size,
            init_bytes,
            is_extern,
        })
    }

    fn parse_kernel(&mut self) -> PtxResult<KernelEntry> {
        let (name, _) = self.expect_ident()?;
        let params = self.parse_param_list(false)?;
        self.skip_performance_directives();
        self.expect(&TokenKind::LBrace)?;
        let body = self.parse_block_body("kernel")?;
        Ok(KernelEntry { name, params, body })
    }

    fn parse_block_body(&mut self, kind_name: &str) -> PtxResult<Vec<Statement>> {
        let mut body = Vec::new();
        let mut scopes = vec![BlockScope {
            id: 0,
            reg_renames: BTreeMap::new(),
            param_renames: BTreeMap::new(),
        }];
        let mut next_scope_id = 1u32;

        while let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::LBrace => {
                    self.next();
                    scopes.push(BlockScope {
                        id: next_scope_id,
                        reg_renames: BTreeMap::new(),
                        param_renames: BTreeMap::new(),
                    });
                    next_scope_id += 1;
                }
                TokenKind::RBrace => {
                    self.next();
                    scopes.pop();
                    if scopes.is_empty() {
                        break;
                    }
                }
                _ => {
                    let stmts = self.parse_statement_batch(&mut scopes)?;
                    body.extend(stmts);
                }
            }
        }
        if !scopes.is_empty() {
            return Err(PtxError::ParseError {
                line: self.current_line(),
                msg: format!("unclosed brace in {kind_name} body"),
            });
        }
        Ok(body)
    }

    fn parse_mem_decl(
        &mut self,
        decl_kind: &str,
        start_line: usize,
    ) -> PtxResult<(u32, PtxType, String, u32)> {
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
                        msg: format!("invalid {decl_kind} .align value {:?}", other.kind),
                    });
                }
                None => {
                    return Err(PtxError::ParseError {
                        line: start_line,
                        msg: "missing value after .align".to_string(),
                    });
                }
            }
        }
        let ty_tok = self.next().ok_or_else(|| PtxError::ParseError {
            line: start_line,
            msg: format!("missing type in {decl_kind} declaration"),
        })?;
        let ty = match &ty_tok.kind {
            TokenKind::Directive(td) => {
                PtxType::from_directive(td).ok_or_else(|| PtxError::ParseError {
                    line: ty_tok.line,
                    msg: format!("unsupported {decl_kind} type `{td}`"),
                })?
            }
            other => {
                return Err(PtxError::ParseError {
                    line: ty_tok.line,
                    msg: format!("expected type directive in {decl_kind}, found {other:?}"),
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
                        msg: format!("invalid {decl_kind} array length {:?}", other.kind),
                    });
                }
                None => {
                    return Err(PtxError::ParseError {
                        line: start_line,
                        msg: format!("missing {decl_kind} array length"),
                    });
                }
            };
            self.expect(&TokenKind::RBracket)?;
            n
        } else {
            1
        };
        self.expect(&TokenKind::Semicolon)?;
        Ok((align.max(ty.byte_size()), ty, name, count))
    }

    fn parse_statement_batch(&mut self, scopes: &mut [BlockScope]) -> PtxResult<Vec<Statement>> {
        let tok = self.peek().cloned().ok_or_else(|| PtxError::ParseError {
            line: self.current_line(),
            msg: "unexpected EOF inside kernel body".to_string(),
        })?;

        // Directives inside kernel body
        if let TokenKind::Directive(ref d) = tok.kind {
            if d == ".loc" {
                // Benign source location debug metadata: `.loc 1 42 5`
                self.next();
                while let Some(t) = self.peek() {
                    if matches!(t.kind, TokenKind::Int(_) | TokenKind::Comma) {
                        self.next();
                    } else {
                        break;
                    }
                }
                return Ok(Vec::new());
            }
            if d == ".pragma" {
                self.next();
                while let Some(t) = self.next() {
                    if t.kind == TokenKind::Semicolon {
                        break;
                    }
                }
                return Ok(Vec::new());
            }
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
                let is_nested = scopes.len() > 1;
                let mut decls = Vec::new();
                loop {
                    let (raw_prefix, _) = self.expect_ident()?;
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
                    let emitted_prefix = if is_nested {
                        if let Some(cur) = scopes.last_mut() {
                            let renamed =
                                format!("%__blk{}_{}", cur.id, raw_prefix.trim_start_matches('%'));
                            match count {
                                Some(n) => {
                                    for idx in 0..n {
                                        cur.reg_renames.insert(
                                            format!("{raw_prefix}{idx}"),
                                            format!("{renamed}{idx}"),
                                        );
                                    }
                                }
                                None => {
                                    cur.reg_renames.insert(raw_prefix, renamed.clone());
                                }
                            }
                            renamed
                        } else {
                            raw_prefix
                        }
                    } else {
                        if !raw_prefix.starts_with('%')
                            && let Some(cur) = scopes.last_mut()
                        {
                            let renamed = format!("%{raw_prefix}");
                            match count {
                                Some(n) => {
                                    for idx in 0..n {
                                        cur.reg_renames.insert(
                                            format!("{raw_prefix}{idx}"),
                                            format!("{renamed}{idx}"),
                                        );
                                    }
                                }
                                None => {
                                    cur.reg_renames.insert(raw_prefix, renamed.clone());
                                }
                            }
                            decls.push(Statement::RegDecl(RegDecl {
                                ty,
                                prefix: renamed,
                                count,
                            }));
                            if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Comma)) {
                                self.next();
                                continue;
                            }
                            break;
                        }
                        raw_prefix
                    };
                    decls.push(Statement::RegDecl(RegDecl {
                        ty,
                        prefix: emitted_prefix,
                        count,
                    }));
                    if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Comma)) {
                        self.next();
                    } else {
                        break;
                    }
                }
                self.expect(&TokenKind::Semicolon)?;
                return Ok(decls);
            }
            if d == ".shared" {
                self.next();
                let (align, ty, name, count) = self.parse_mem_decl(".shared", tok.line)?;
                return Ok(vec![Statement::SharedDecl(SharedDecl {
                    align,
                    ty,
                    name,
                    count,
                })]);
            }
            if d == ".local" {
                self.next();
                let (align, ty, name, count) = self.parse_mem_decl(".local", tok.line)?;
                return Ok(vec![Statement::LocalDecl(LocalDecl {
                    align,
                    ty,
                    name,
                    count,
                })]);
            }
            if d == ".param" {
                self.next();
                let (align, ty, raw_name, count) = self.parse_mem_decl(".param", tok.line)?;
                let name = if scopes.len() > 1
                    && let Some(cur) = scopes.last_mut()
                {
                    let renamed = format!("__sp{}_{raw_name}", cur.id);
                    cur.param_renames.insert(raw_name, renamed.clone());
                    renamed
                } else {
                    raw_name
                };
                return Ok(vec![Statement::ParamDecl(ParamDecl {
                    align,
                    ty,
                    name,
                    count,
                })]);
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
            return Ok(vec![Statement::Label(label)]);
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
            let (raw_reg, _) = self.expect_ident()?;
            let reg = lookup_reg_rename(scopes, &raw_reg)
                .map(str::to_string)
                .unwrap_or(raw_reg);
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

        // Device helper function call:
        //   call (%r1, ...), callee, (%arg1, ...);
        //   call callee, (%arg1, ...);
        if opcode == "call" {
            let mut ret_regs = Vec::new();
            if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LParen)) {
                self.next();
                while !matches!(self.peek().map(|t| &t.kind), Some(TokenKind::RParen) | None) {
                    let (r, _) = self.expect_ident()?;
                    let mapped = lookup_reg_rename(scopes, &r)
                        .map(str::to_string)
                        .unwrap_or(r);
                    ret_regs.push(mapped);
                    if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Comma)) {
                        self.next();
                    }
                }
                self.expect(&TokenKind::RParen)?;
                self.expect(&TokenKind::Comma)?;
            }
            let (callee, _) = self.expect_ident()?;
            let mut args = Vec::new();
            if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Comma)) {
                self.next();
                self.expect(&TokenKind::LParen)?;
                while !matches!(self.peek().map(|t| &t.kind), Some(TokenKind::RParen) | None) {
                    let op = self.parse_operand()?;
                    args.push(resolve_scoped_operand(op, scopes));
                    if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Comma)) {
                        self.next();
                    }
                }
                self.expect(&TokenKind::RParen)?;
            }
            self.expect(&TokenKind::Semicolon)?;
            return Ok(vec![Statement::Call(CallStmt {
                line,
                guard,
                ret_regs,
                callee,
                args,
            })]);
        }

        let mut operands = Vec::new();
        while !matches!(
            self.peek().map(|t| &t.kind),
            Some(TokenKind::Semicolon) | None
        ) {
            let op = self.parse_operand()?;
            operands.push(resolve_scoped_operand(op, scopes));
            if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Comma)) {
                self.next();
            }
        }
        self.expect(&TokenKind::Semicolon)?;

        Ok(vec![Statement::Inst(Instruction {
            line,
            guard,
            opcode,
            modifiers,
            operands,
        })])
    }

    fn parse_operand(&mut self) -> PtxResult<Operand> {
        let tok = self.next().ok_or_else(|| PtxError::ParseError {
            line: self.current_line(),
            msg: "unexpected EOF while parsing operand".to_string(),
        })?;
        match tok.kind {
            TokenKind::LBrace => {
                // Vector operand: `{ %f1, %f2 }` or `{ %f1, %f2, %f3, %f4 }`
                let mut elems = Vec::new();
                while !matches!(self.peek().map(|t| &t.kind), Some(TokenKind::RBrace) | None) {
                    elems.push(self.parse_operand()?);
                    if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Comma)) {
                        self.next();
                    }
                }
                self.expect(&TokenKind::RBrace)?;
                Ok(Operand::Vector(elems))
            }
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
                } else if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Minus)) {
                    self.next();
                    match self.next() {
                        Some(Token {
                            kind: TokenKind::Int(v),
                            ..
                        }) => -v,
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
            TokenKind::Bang => {
                // Negated predicate source operand (e.g. `vote.sync.ballot.b32 %r1, !%p1, %r2`)
                let inner = self.parse_operand()?;
                Ok(Operand::NegPred(Box::new(inner)))
            }
            TokenKind::Ident(s) => {
                // Paired destination operand `d|p` (e.g. `shfl.sync.down.b32 %r1|%p1, ...` or `r0|p`)
                if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Pipe)) {
                    self.next();
                    let (pred, _pred_line) = self.expect_ident()?;
                    return Ok(Operand::PairedDst { val: s, pred });
                }
                if SPECIAL_REGS.contains(&s.as_str()) || s.starts_with("%envreg") {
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

fn type_directive(ty: PtxType) -> String {
    match ty {
        PtxType::Pred => ".pred",
        PtxType::U8 => ".u8",
        PtxType::S8 => ".s8",
        PtxType::B8 => ".b8",
        PtxType::U16 => ".u16",
        PtxType::S16 => ".s16",
        PtxType::B16 => ".b16",
        PtxType::F16 => ".f16",
        PtxType::U32 => ".u32",
        PtxType::S32 => ".s32",
        PtxType::B32 => ".b32",
        PtxType::U64 => ".u64",
        PtxType::S64 => ".s64",
        PtxType::B64 => ".b64",
        PtxType::F32 => ".f32",
        PtxType::F64 => ".f64",
    }
    .to_string()
}

fn rename_reg(prefix: &str, name: &str) -> String {
    format!("%{prefix}_{}", name.trim_start_matches('%'))
}

fn rename_operand(
    op: &Operand,
    prefix: &str,
    label_set: &BTreeSet<String>,
    local_set: &BTreeSet<String>,
) -> Operand {
    match op {
        Operand::Reg(r) => Operand::Reg(rename_reg(prefix, r)),
        Operand::Address { base, offset } => {
            if base.starts_with('%') {
                Operand::Address {
                    base: rename_reg(prefix, base),
                    offset: *offset,
                }
            } else if local_set.contains(base) {
                Operand::Address {
                    base: format!("{prefix}_{base}"),
                    offset: *offset,
                }
            } else {
                op.clone()
            }
        }
        Operand::Symbol(s) => {
            if label_set.contains(s) || local_set.contains(s) {
                Operand::Symbol(format!("{prefix}_{s}"))
            } else {
                op.clone()
            }
        }
        Operand::Vector(elems) => Operand::Vector(
            elems
                .iter()
                .map(|e| rename_operand(e, prefix, label_set, local_set))
                .collect(),
        ),
        Operand::PairedDst { val, pred } => Operand::PairedDst {
            val: if val.starts_with('%') {
                rename_reg(prefix, val)
            } else {
                val.clone()
            },
            pred: if pred.starts_with('%') {
                rename_reg(prefix, pred)
            } else {
                pred.clone()
            },
        },
        Operand::NegPred(inner) => Operand::NegPred(Box::new(rename_operand(
            inner, prefix, label_set, local_set,
        ))),
        _ => op.clone(),
    }
}

fn inline_body_recursive(
    body: &[Statement],
    funcs: &BTreeMap<String, DeviceFunc>,
    extern_funcs: &BTreeSet<String>,
    call_stack: &mut Vec<String>,
    counter: &mut u32,
) -> PtxResult<Vec<Statement>> {
    let mut out = Vec::with_capacity(body.len());
    for stmt in body {
        let Statement::Call(call) = stmt else {
            out.push(stmt.clone());
            continue;
        };
        if !funcs.contains_key(&call.callee) && extern_funcs.contains(&call.callee) {
            out.push(Statement::Call(call.clone()));
            continue;
        }
        if call_stack.contains(&call.callee) {
            return Err(PtxError::SemanticError {
                msg: format!(
                    "recursive PTX device function call `{}` at line {} is unsupported",
                    call.callee, call.line
                ),
            });
        }
        let callee = funcs
            .get(&call.callee)
            .ok_or_else(|| PtxError::SemanticError {
                msg: format!(
                    "call to unknown PTX device function `{}` at line {}",
                    call.callee, call.line
                ),
            })?;
        if call.args.len() != callee.params.len() {
            return Err(PtxError::SemanticError {
                msg: format!(
                    "call to `{}` expected {} args, got {} at line {}",
                    call.callee,
                    callee.params.len(),
                    call.args.len(),
                    call.line
                ),
            });
        }
        if call.ret_regs.len() != callee.ret_params.len() {
            return Err(PtxError::SemanticError {
                msg: format!(
                    "call to `{}` expected {} return regs, got {} at line {}",
                    call.callee,
                    callee.ret_params.len(),
                    call.ret_regs.len(),
                    call.line
                ),
            });
        }

        call_stack.push(call.callee.clone());
        let expanded_callee_body =
            inline_body_recursive(&callee.body, funcs, extern_funcs, call_stack, counter)?;
        call_stack.pop();

        let id = *counter;
        *counter += 1;
        let prefix = format!("__inl_{id}");
        let skip_lbl = format!("{prefix}_SKIP");
        let end_lbl = format!("{prefix}_RET");

        let mut label_set = BTreeSet::new();
        let mut local_set = BTreeSet::new();
        for s in &expanded_callee_body {
            match s {
                Statement::Label(l) => {
                    label_set.insert(l.clone());
                }
                Statement::LocalDecl(ld) => {
                    local_set.insert(ld.name.clone());
                }
                _ => {}
            }
        }

        // Declare renamed parameter & return registers upfront (always outside conditional skip!)
        for p in &callee.params {
            out.push(Statement::RegDecl(RegDecl {
                ty: p.ty,
                prefix: rename_reg(&prefix, &p.name),
                count: None,
            }));
        }
        for rp in &callee.ret_params {
            out.push(Statement::RegDecl(RegDecl {
                ty: rp.ty,
                prefix: rename_reg(&prefix, &rp.name),
                count: None,
            }));
        }
        for s in &expanded_callee_body {
            match s {
                Statement::RegDecl(rd) => {
                    out.push(Statement::RegDecl(RegDecl {
                        ty: rd.ty,
                        prefix: rename_reg(&prefix, &rd.prefix),
                        count: rd.count,
                    }));
                }
                Statement::LocalDecl(ld) => {
                    out.push(Statement::LocalDecl(LocalDecl {
                        align: ld.align,
                        ty: ld.ty,
                        name: format!("{prefix}_{}", ld.name),
                        count: ld.count,
                    }));
                }
                _ => {}
            }
        }

        if let Some(guard) = &call.guard {
            out.push(Statement::Inst(Instruction {
                line: call.line,
                guard: Some(GuardPred {
                    negated: !guard.negated,
                    reg: guard.reg.clone(),
                }),
                opcode: "bra".to_string(),
                modifiers: Vec::new(),
                operands: vec![Operand::Symbol(skip_lbl.clone())],
            }));
        }

        // Bind call arguments -> renamed callee parameter registers
        for (p, arg) in callee.params.iter().zip(call.args.iter()) {
            out.push(Statement::Inst(Instruction {
                line: call.line,
                guard: None,
                opcode: "mov".to_string(),
                modifiers: vec![type_directive(p.ty)],
                operands: vec![Operand::Reg(rename_reg(&prefix, &p.name)), arg.clone()],
            }));
        }

        // Emit alpha-renamed body instructions (turning `ret` into jump to `end_lbl`)
        let has_early_ret = expanded_callee_body.iter().enumerate().any(|(idx, s)| {
            matches!(s, Statement::Inst(i) if i.opcode == "ret")
                && idx + 1 < expanded_callee_body.len()
        });
        for s in &expanded_callee_body {
            match s {
                Statement::RegDecl(_) | Statement::LocalDecl(_) | Statement::ParamDecl(_) => {}
                Statement::SharedDecl(sd) => out.push(Statement::SharedDecl(sd.clone())),
                Statement::Label(l) => out.push(Statement::Label(format!("{prefix}_{l}"))),
                Statement::Inst(inst) => {
                    let guard = inst.guard.as_ref().map(|g| GuardPred {
                        negated: g.negated,
                        reg: rename_reg(&prefix, &g.reg),
                    });
                    if inst.opcode == "ret" {
                        if has_early_ret || guard.is_some() {
                            out.push(Statement::Inst(Instruction {
                                line: inst.line,
                                guard,
                                opcode: "bra".to_string(),
                                modifiers: Vec::new(),
                                operands: vec![Operand::Symbol(end_lbl.clone())],
                            }));
                        }
                    } else if inst.opcode == "ld" && inst.modifiers.iter().any(|m| m == ".param") {
                        // Translate `ld.param.T %dst, [p]` inside `.func` -> `mov.T %dst, %__inl_p`
                        if let (Some(dst), Some(Operand::Address { base, offset: 0 })) =
                            (inst.operands.first(), inst.operands.get(1))
                        {
                            let ty_mods: Vec<String> = inst
                                .modifiers
                                .iter()
                                .filter(|m| PtxType::from_directive(m).is_some())
                                .cloned()
                                .collect();
                            out.push(Statement::Inst(Instruction {
                                line: inst.line,
                                guard,
                                opcode: "mov".to_string(),
                                modifiers: ty_mods,
                                operands: vec![
                                    rename_operand(dst, &prefix, &label_set, &local_set),
                                    Operand::Reg(rename_reg(&prefix, base)),
                                ],
                            }));
                        }
                    } else if inst.opcode == "st" && inst.modifiers.iter().any(|m| m == ".param") {
                        // Translate `st.param.T [ret_p], %src` inside `.func` -> `mov.T %__inl_ret_p, %src`
                        if let (Some(Operand::Address { base, offset: 0 }), Some(src)) =
                            (inst.operands.first(), inst.operands.get(1))
                        {
                            let ty_mods: Vec<String> = inst
                                .modifiers
                                .iter()
                                .filter(|m| PtxType::from_directive(m).is_some())
                                .cloned()
                                .collect();
                            out.push(Statement::Inst(Instruction {
                                line: inst.line,
                                guard,
                                opcode: "mov".to_string(),
                                modifiers: ty_mods,
                                operands: vec![
                                    Operand::Reg(rename_reg(&prefix, base)),
                                    rename_operand(src, &prefix, &label_set, &local_set),
                                ],
                            }));
                        }
                    } else {
                        out.push(Statement::Inst(Instruction {
                            line: inst.line,
                            guard,
                            opcode: inst.opcode.clone(),
                            modifiers: inst.modifiers.clone(),
                            operands: inst
                                .operands
                                .iter()
                                .map(|op| rename_operand(op, &prefix, &label_set, &local_set))
                                .collect(),
                        }));
                    }
                }
                Statement::Call(_) => {}
            }
        }

        if has_early_ret {
            out.push(Statement::Label(end_lbl));
        }

        // Copy renamed return registers -> caller return destinations
        for (rp, caller_dst) in callee.ret_params.iter().zip(call.ret_regs.iter()) {
            out.push(Statement::Inst(Instruction {
                line: call.line,
                guard: None,
                opcode: "mov".to_string(),
                modifiers: vec![type_directive(rp.ty)],
                operands: vec![
                    Operand::Reg(caller_dst.clone()),
                    Operand::Reg(rename_reg(&prefix, &rp.name)),
                ],
            }));
        }

        if call.guard.is_some() {
            out.push(Statement::Label(skip_lbl));
        }
    }
    Ok(out)
}

fn inline_all_device_functions(module: &mut PtxModule) -> PtxResult<()> {
    let funcs: BTreeMap<String, DeviceFunc> = module
        .functions
        .iter()
        .map(|f| (f.name.clone(), f.clone()))
        .collect();
    let extern_funcs: BTreeSet<String> =
        module.extern_funcs.iter().map(|f| f.name.clone()).collect();
    let mut counter = 0u32;
    for kernel in &mut module.kernels {
        let mut stack = Vec::new();
        kernel.body = inline_body_recursive(
            &kernel.body,
            &funcs,
            &extern_funcs,
            &mut stack,
            &mut counter,
        )?;
    }
    Ok(())
}

/// Parses a PTX source string into a `PtxModule`.
pub fn parse_ptx(src: &str) -> PtxResult<PtxModule> {
    let tokens = tokenize(src)?;
    let mut parser = Parser::new(tokens);
    parser.parse_module()
}
