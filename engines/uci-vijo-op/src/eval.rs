//! The one interface the search uses to score a position. It picks the network
//! when one is loaded and enabled, else the hand-written evaluation.

use std::sync::Arc;

use crate::board::Board;
use crate::classic;
use crate::nnue::{Accumulator, Network};
use crate::types::*;

pub struct Evaluator {
    net: Option<Arc<Network>>,
    acc: Accumulator,
}

impl Evaluator {
    pub fn new() -> Evaluator {
        Evaluator { net: None, acc: Accumulator::new() }
    }

    /// `None` selects the hand-written evaluation.
    pub fn set_net(&mut self, net: Option<Arc<Network>>) {
        self.net = net;
    }

    pub fn reset(&mut self, root: &Board) {
        self.acc.reset(root);
    }

    /// Must be called for every move (or `Move::NONE` for a null move).
    #[inline(always)]
    pub fn push(&mut self, before: &Board, m: Move) {
        if self.net.is_some() {
            self.acc.push(before, m);
        }
    }

    #[inline(always)]
    pub fn pop(&mut self) {
        if self.net.is_some() {
            self.acc.pop();
        }
    }

    /// Raw score in centipawns for the side to move.
    pub fn evaluate(&mut self, b: &Board) -> i32 {
        let raw = match &self.net {
            Some(net) => self.acc.evaluate(net, b),
            None => classic::evaluate(b),
        };
        raw.clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }
}

/// Fades the score as the 50-move limit gets near.
pub fn fade(b: &Board, raw: i32) -> i32 {
    raw * (220 - (b.halfmove as i32).min(100)) / 220
}

/// The network built into this binary, if any.
pub fn embedded_net() -> Option<Arc<Network>> {
    #[cfg(has_net)]
    {
        let bytes = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/net/vijo-op.nnue"));
        return Some(Arc::from(Network::from_bytes(bytes).expect("embedded net is valid")));
    }
    #[cfg(not(has_net))]
    None
}
