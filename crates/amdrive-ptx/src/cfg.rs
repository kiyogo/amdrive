//! Control-Flow Graph (CFG) builder, dominator & natural-loop analyzer,
//! irreducibility detector, and structurization support for PTX kernels.

use crate::ast::{GuardPred, KernelEntry, Operand, Statement};
use crate::error::{PtxError, PtxResult};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Terminator {
    Jump(usize),
    CondJump {
        guard: GuardPred,
        true_bb: usize,
        false_bb: usize,
    },
    Return,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BasicBlock {
    pub id: usize,
    pub label: Option<String>,
    pub stmts: Vec<Statement>,
    pub term: Terminator,
    pub preds: Vec<usize>,
    pub succs: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct ControlFlowGraph {
    pub blocks: Vec<BasicBlock>,
    pub entry: usize,
    pub reachable: Vec<bool>,
    pub rpo: Vec<usize>,
    pub idom: Vec<Option<usize>>,
    pub natural_loops: BTreeMap<usize, BTreeSet<usize>>,
    pub is_irreducible: bool,
}

impl ControlFlowGraph {
    /// Builds a CFG from a `KernelEntry`, computes reachability, RPO,
    /// immediate dominators (Cooper-Harvey-Kennedy), natural loops, and
    /// detects irreducibility via multi-entry SCC analysis.
    pub fn build(kernel: &KernelEntry) -> PtxResult<Self> {
        let mut exec_stmts: Vec<&Statement> = Vec::new();
        for stmt in &kernel.body {
            match stmt {
                Statement::RegDecl(_)
                | Statement::SharedDecl(_)
                | Statement::LocalDecl(_)
                | Statement::ParamDecl(_) => {}
                Statement::Label(_) | Statement::Inst(_) | Statement::Call(_) => {
                    exec_stmts.push(stmt);
                }
            }
        }

        if exec_stmts.is_empty() {
            return Ok(Self {
                blocks: vec![BasicBlock {
                    id: 0,
                    label: None,
                    stmts: Vec::new(),
                    term: Terminator::Return,
                    preds: Vec::new(),
                    succs: Vec::new(),
                }],
                entry: 0,
                reachable: vec![true],
                rpo: vec![0],
                idom: vec![None],
                natural_loops: BTreeMap::new(),
                is_irreducible: false,
            });
        }

        // Phase 1: Assign block IDs to every statement boundary that starts a basic block.
        // We emit a sequential list of raw blocks by splitting at labels and after terminators.
        #[derive(Clone)]
        enum PendingTerm {
            Fallthrough,
            JumpLabel(String, usize),
            CondLabel {
                guard: GuardPred,
                target: String,
                line: usize,
            },
            CondReturn {
                guard: GuardPred,
            },
            Return,
        }

        struct RawBlock {
            id: usize,
            label: Option<String>,
            stmts: Vec<Statement>,
            pending: PendingTerm,
        }

        let mut raw_blocks: Vec<RawBlock> = Vec::new();
        let mut label_to_bb: BTreeMap<String, usize> = BTreeMap::new();
        let mut cur_label: Option<String> = None;
        let mut cur_stmts: Vec<Statement> = Vec::new();
        let mut after_uncond_term = false;

        let flush_block = |raw_blocks: &mut Vec<RawBlock>,
                           cur_label: &mut Option<String>,
                           cur_stmts: &mut Vec<Statement>,
                           pending: PendingTerm| {
            let id = raw_blocks.len();
            raw_blocks.push(RawBlock {
                id,
                label: cur_label.take(),
                stmts: std::mem::take(cur_stmts),
                pending,
            });
        };

        for stmt in exec_stmts {
            match stmt {
                Statement::Label(lbl) => {
                    if !after_uncond_term && (cur_label.is_some() || !cur_stmts.is_empty()) {
                        flush_block(
                            &mut raw_blocks,
                            &mut cur_label,
                            &mut cur_stmts,
                            PendingTerm::Fallthrough,
                        );
                    }
                    after_uncond_term = false;
                    // If multiple labels map to the same point, attach label_to_bb to the upcoming block ID.
                    if let Some(prev_lbl) = cur_label.take() {
                        let id = raw_blocks.len();
                        raw_blocks.push(RawBlock {
                            id,
                            label: Some(prev_lbl),
                            stmts: Vec::new(),
                            pending: PendingTerm::Fallthrough,
                        });
                    }
                    let bb_id = raw_blocks.len();
                    label_to_bb.insert(lbl.clone(), bb_id);
                    cur_label = Some(lbl.clone());
                }
                Statement::Call(_) => {
                    if after_uncond_term {
                        continue;
                    }
                    cur_stmts.push((*stmt).clone());
                }
                Statement::Inst(inst) => {
                    if after_uncond_term {
                        continue;
                    }
                    if inst.opcode == "bra" {
                        let Some(Operand::Symbol(target)) = inst.operands.first() else {
                            return Err(PtxError::SemanticError {
                                msg: format!("bra requires target label at line {}", inst.line),
                            });
                        };
                        if let Some(guard) = &inst.guard {
                            flush_block(
                                &mut raw_blocks,
                                &mut cur_label,
                                &mut cur_stmts,
                                PendingTerm::CondLabel {
                                    guard: guard.clone(),
                                    target: target.clone(),
                                    line: inst.line,
                                },
                            );
                        } else {
                            flush_block(
                                &mut raw_blocks,
                                &mut cur_label,
                                &mut cur_stmts,
                                PendingTerm::JumpLabel(target.clone(), inst.line),
                            );
                            after_uncond_term = true;
                        }
                    } else if matches!(inst.opcode.as_str(), "ret" | "exit" | "trap") {
                        if let Some(guard) = &inst.guard {
                            flush_block(
                                &mut raw_blocks,
                                &mut cur_label,
                                &mut cur_stmts,
                                PendingTerm::CondReturn {
                                    guard: guard.clone(),
                                },
                            );
                        } else {
                            flush_block(
                                &mut raw_blocks,
                                &mut cur_label,
                                &mut cur_stmts,
                                PendingTerm::Return,
                            );
                            after_uncond_term = true;
                        }
                    } else {
                        cur_stmts.push((*stmt).clone());
                    }
                }
                _ => {}
            }
        }

        if !after_uncond_term
            && (cur_label.is_some() || !cur_stmts.is_empty() || raw_blocks.is_empty())
        {
            flush_block(
                &mut raw_blocks,
                &mut cur_label,
                &mut cur_stmts,
                PendingTerm::Return,
            );
        }

        let need_ret_sink = raw_blocks.iter().any(|b| {
            matches!(b.pending, PendingTerm::CondReturn { .. })
                || (b.id + 1 == raw_blocks.len()
                    && matches!(b.pending, PendingTerm::CondLabel { .. }))
        });
        let ret_sink_id = if need_ret_sink {
            let id = raw_blocks.len();
            raw_blocks.push(RawBlock {
                id,
                label: None,
                stmts: Vec::new(),
                pending: PendingTerm::Return,
            });
            Some(id)
        } else {
            None
        };

        let n = raw_blocks.len();
        let mut blocks = Vec::with_capacity(n);
        for rb in raw_blocks {
            let term = match rb.pending {
                PendingTerm::Return => Terminator::Return,
                PendingTerm::Fallthrough => {
                    if rb.id + 1 < n && ret_sink_id != Some(rb.id + 1) {
                        Terminator::Jump(rb.id + 1)
                    } else {
                        Terminator::Return
                    }
                }
                PendingTerm::JumpLabel(ref target, line) => {
                    let &tbb = label_to_bb
                        .get(target)
                        .ok_or_else(|| PtxError::SemanticError {
                            msg: format!("unknown branch target `{target}` at line {line}"),
                        })?;
                    Terminator::Jump(tbb)
                }
                PendingTerm::CondLabel {
                    guard,
                    target,
                    line,
                } => {
                    let &tbb = label_to_bb
                        .get(&target)
                        .ok_or_else(|| PtxError::SemanticError {
                            msg: format!("unknown branch target `{target}` at line {line}"),
                        })?;
                    if rb.id + 1 < n && ret_sink_id != Some(rb.id + 1) {
                        Terminator::CondJump {
                            guard,
                            true_bb: tbb,
                            false_bb: rb.id + 1,
                        }
                    } else {
                        let sink = ret_sink_id.unwrap_or(rb.id);
                        Terminator::CondJump {
                            guard,
                            true_bb: tbb,
                            false_bb: sink,
                        }
                    }
                }
                PendingTerm::CondReturn { guard } => {
                    let sink = ret_sink_id.unwrap_or(rb.id);
                    let false_bb = if rb.id + 1 < n && rb.id + 1 != sink {
                        rb.id + 1
                    } else {
                        sink
                    };
                    Terminator::CondJump {
                        guard,
                        true_bb: sink,
                        false_bb,
                    }
                }
            };
            let succs = match &term {
                Terminator::Jump(t) => vec![*t],
                Terminator::CondJump {
                    true_bb, false_bb, ..
                } => {
                    if true_bb == false_bb {
                        vec![*true_bb]
                    } else {
                        vec![*true_bb, *false_bb]
                    }
                }
                Terminator::Return => Vec::new(),
            };
            blocks.push(BasicBlock {
                id: rb.id,
                label: rb.label,
                stmts: rb.stmts,
                term,
                preds: Vec::new(),
                succs,
            });
        }

        for id in 0..n {
            let succs = blocks[id].succs.clone();
            for s in succs {
                blocks[s].preds.push(id);
            }
        }

        // Phase 2: Reachability & Reverse Postorder
        let mut reachable = vec![false; n];
        let mut postorder = Vec::with_capacity(n);
        let mut visited = vec![false; n];
        fn dfs(u: usize, blocks: &[BasicBlock], visited: &mut [bool], postorder: &mut Vec<usize>) {
            // Iterative DFS avoids blowing the Rust call stack on 2000-block kernels.
            let mut stack: Vec<(usize, usize)> = vec![(u, 0)];
            visited[u] = true;
            while let Some((node, next_s)) = stack.last_mut() {
                let s_idx = *next_s;
                let n_id = *node;
                if s_idx < blocks[n_id].succs.len() {
                    *next_s += 1;
                    let succ = blocks[n_id].succs[s_idx];
                    if !visited[succ] {
                        visited[succ] = true;
                        stack.push((succ, 0));
                    }
                } else {
                    postorder.push(n_id);
                    stack.pop();
                }
            }
        }
        dfs(0, &blocks, &mut visited, &mut postorder);
        for (idx, &v) in visited.iter().enumerate() {
            reachable[idx] = v;
        }
        postorder.reverse();
        let rpo = postorder;

        // Phase 3: Cooper-Harvey-Kennedy iterative dominator algorithm
        let mut rpo_num = vec![usize::MAX; n];
        for (pos, &bb) in rpo.iter().enumerate() {
            rpo_num[bb] = pos;
        }
        let mut idom = vec![None; n];
        idom[0] = Some(0);

        let intersect =
            |mut b1: usize, mut b2: usize, idom: &[Option<usize>], rpo_num: &[usize]| {
                while b1 != b2 {
                    while rpo_num[b1] > rpo_num[b2] {
                        b1 = idom[b1].unwrap_or(0);
                    }
                    while rpo_num[b2] > rpo_num[b1] {
                        b2 = idom[b2].unwrap_or(0);
                    }
                }
                b1
            };

        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new_idom: Option<usize> = None;
                for &p in &blocks[b].preds {
                    if !reachable[p] || idom[p].is_none() {
                        continue;
                    }
                    new_idom = Some(match new_idom {
                        None => p,
                        Some(cur) => intersect(p, cur, &idom, &rpo_num),
                    });
                }
                if new_idom.is_some() && idom[b] != new_idom {
                    idom[b] = new_idom;
                    changed = true;
                }
            }
        }
        idom[0] = None;

        let dominates = |a: usize, mut b: usize| -> bool {
            if a == b {
                return true;
            }
            while let Some(d) = idom[b] {
                if d == a {
                    return true;
                }
                if d == b {
                    break;
                }
                b = d;
            }
            false
        };

        // Phase 4: Natural loops & Irreducibility (Tarjan SCC multi-entry check)
        let mut natural_loops: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for &u in &rpo {
            for &h in &blocks[u].succs {
                if reachable[h] && dominates(h, u) {
                    let body = natural_loops.entry(h).or_insert_with(|| {
                        let mut s = BTreeSet::new();
                        s.insert(h);
                        s
                    });
                    if body.insert(u) {
                        let mut q = VecDeque::new();
                        q.push_back(u);
                        while let Some(cur) = q.pop_front() {
                            for &p in &blocks[cur].preds {
                                if reachable[p] && body.insert(p) {
                                    q.push_back(p);
                                }
                            }
                        }
                    }
                }
            }
        }

        let is_irreducible = detect_irreducible(&blocks, &reachable, &idom);

        Ok(Self {
            blocks,
            entry: 0,
            reachable,
            rpo,
            idom,
            natural_loops,
            is_irreducible,
        })
    }
}

/// Exact Hecht-Ullman irreducibility test: a flowgraph is reducible iff
/// removing all natural back-edges `(u -> h where h dominates u)` leaves a DAG.
fn detect_irreducible(blocks: &[BasicBlock], reachable: &[bool], idom: &[Option<usize>]) -> bool {
    let n = blocks.len();
    let dominates = |a: usize, mut b: usize| -> bool {
        if a == b {
            return true;
        }
        while let Some(d) = idom[b] {
            if d == a {
                return true;
            }
            if d == b {
                break;
            }
            b = d;
        }
        false
    };

    let mut color = vec![0u8; n]; // 0 = unvisited, 1 = on stack, 2 = finished
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    color[0] = 1;
    while let Some((u, si)) = stack.last_mut() {
        let u_id = *u;
        let idx = *si;
        if idx < blocks[u_id].succs.len() {
            *si += 1;
            let v = blocks[u_id].succs[idx];
            if !reachable[v] || dominates(v, u_id) {
                continue;
            }
            if color[v] == 1 {
                return true;
            }
            if color[v] == 0 {
                color[v] = 1;
                stack.push((v, 0));
            }
        } else {
            color[u_id] = 2;
            stack.pop();
        }
    }
    false
}
