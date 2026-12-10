//! A single-kyoku board that Python can drive step by step, copy, and start
//! from an arbitrary (sampled) wall. Used by Hikari's inference-time search:
//! sample the hidden tiles, replay the public history on the sampled wall,
//! then copy the board once per candidate action and roll it out.
//!
//! Python usage (`from libriichi.arena import SearchBoard`):
//!
//! ```python
//! b = SearchBoard.from_seed((nonce, key), kyoku=0, honba=0, kyotaku=0, scores=[25000] * 4)
//! while not b.ended:
//!     for p in b.actors():
//!         obs, mask = b.encode_obs(p, 4)
//!         b.set_action(p, pick(obs, mask))
//!     b.step()
//! ```

use super::board::{Board, BoardState, Poll};
use crate::algo::shanten;
use crate::mjai::{Event, EventExt};
use crate::state::PlayerState;
use crate::tile::Tile;
use crate::{must_tile, tu8};
use std::array;
use std::str::FromStr;

use anyhow::{Context, Result, anyhow, bail, ensure};
use ndarray::{Array2, Array3, Axis, stack};
use numpy::{PyArray1, PyArray2, PyArray3};
use pyo3::prelude::*;
use rayon::prelude::*;
use serde_json as json;

#[pyclass(module = "libriichi.arena")]
#[derive(Clone)]
pub struct SearchBoard {
    state: BoardState,
    reactions: [EventExt; 4],
    #[pyo3(get)]
    ended: bool,
    #[pyo3(get)]
    start_scores: [i32; 4],
    #[pyo3(get)]
    kyoku: u8,
    #[pyo3(get)]
    honba: u8,
    #[pyo3(get)]
    start_kyotaku: u8,
}

fn parse_tiles(tiles: &[String]) -> Result<Vec<Tile>> {
    tiles
        .iter()
        .map(|s| Tile::from_str(s).map_err(|e| anyhow!("{e:?}")))
        .collect()
}

impl SearchBoard {
    fn from_board(board: Board) -> Result<Self> {
        let kyoku = board.kyoku;
        let honba = board.honba;
        let start_kyotaku = board.kyotaku;
        let start_scores = board.scores;
        let mut s = Self {
            state: board.into_state(),
            reactions: Default::default(),
            ended: false,
            start_scores,
            kyoku,
            honba,
            start_kyotaku,
        };
        s.step()?;
        Ok(s)
    }

    fn player(&self, player: u8) -> Result<&PlayerState> {
        ensure!(player < 4, "invalid player {player}");
        Ok(&self.state.agent_context().player_states[player as usize])
    }
}

/// Converts a Mortal action index (0..46) into an mjai event, exactly like
/// `MortalBatchAgent::get_reaction`. For kan, `kan_tile` picks among several
/// ankan / kakan candidates (the first one is used if it is `None`).
pub fn action_to_event(
    state: &PlayerState,
    action: usize,
    kan_tile: Option<Tile>,
) -> Result<Event> {
    let actor = state.player_id();
    let akas_in_hand = state.akas_in_hand();
    let cans = state.last_cans();
    let last_kawa = || {
        state
            .last_kawa_tile()
            .context("invalid state: no last kawa tile")
    };
    let aka_idx = |t: Tile| match t.deaka().as_u8() / 9 {
        k @ 0..=2 => akas_in_hand[k as usize],
        _ => false,
    };

    let ev = match action {
        0..=36 => {
            ensure!(cans.can_discard, "cannot discard: {}", state.brief_info());
            let pai = must_tile!(action);
            let tsumogiri = state.last_self_tsumo().is_some_and(|t| t == pai);
            Event::Dahai {
                actor,
                pai,
                tsumogiri,
            }
        }
        37 => {
            ensure!(cans.can_riichi, "cannot riichi: {}", state.brief_info());
            Event::Reach { actor }
        }
        38..=40 => {
            let pai = last_kawa()?;
            let (a, b) = match action {
                38 => {
                    ensure!(cans.can_chi_low, "cannot chi low: {}", state.brief_info());
                    (pai.next(), pai.next().next())
                }
                39 => {
                    ensure!(cans.can_chi_mid, "cannot chi mid: {}", state.brief_info());
                    (pai.prev(), pai.next())
                }
                _ => {
                    ensure!(cans.can_chi_high, "cannot chi high: {}", state.brief_info());
                    (pai.prev().prev(), pai.prev())
                }
            };
            // use the red five if one of the consumed tiles is a five and we hold it
            let consumed = if (a.as_u8() % 9 == 4 || b.as_u8() % 9 == 4) && aka_idx(a) {
                [a.akaize(), b.akaize()]
            } else {
                [a, b]
            };
            Event::Chi {
                actor,
                target: cans.target_actor,
                pai,
                consumed,
            }
        }
        41 => {
            ensure!(cans.can_pon, "cannot pon: {}", state.brief_info());
            let pai = last_kawa()?;
            let is_five = matches!(pai.deaka().as_u8(), tu8!(5m) | tu8!(5p) | tu8!(5s));
            let consumed = if is_five && aka_idx(pai) {
                [pai.akaize(), pai.deaka()]
            } else {
                [pai.deaka(); 2]
            };
            Event::Pon {
                actor,
                target: cans.target_actor,
                pai,
                consumed,
            }
        }
        42 => {
            ensure!(cans.can_kan(), "cannot kan: {}", state.brief_info());
            let ankan_candidates = state.ankan_candidates();
            let kakan_candidates = state.kakan_candidates();
            if cans.can_daiminkan {
                let tile = last_kawa()?;
                let consumed = if tile.is_aka() {
                    [tile.deaka(); 3]
                } else {
                    [tile.akaize(), tile, tile]
                };
                Event::Daiminkan {
                    actor,
                    target: cans.target_actor,
                    pai: tile,
                    consumed,
                }
            } else {
                let tile = match kan_tile {
                    Some(t) => {
                        let t = t.deaka();
                        ensure!(
                            ankan_candidates.contains(&t) || kakan_candidates.contains(&t),
                            "kan tile {t} not a candidate: {}",
                            state.brief_info()
                        );
                        t
                    }
                    None if cans.can_ankan => ankan_candidates[0],
                    None => kakan_candidates[0],
                };
                if cans.can_ankan && ankan_candidates.contains(&tile) {
                    Event::Ankan {
                        actor,
                        consumed: [tile.akaize(), tile, tile, tile],
                    }
                } else {
                    let is_five = matches!(tile.as_u8(), tu8!(5m) | tu8!(5p) | tu8!(5s));
                    let (pai, consumed) = if is_five && aka_idx(tile) {
                        (tile.akaize(), [tile.deaka(); 3])
                    } else {
                        (tile.deaka(), [tile.akaize(), tile.deaka(), tile.deaka()])
                    };
                    Event::Kakan {
                        actor,
                        pai,
                        consumed,
                    }
                }
            }
        }
        43 => {
            ensure!(cans.can_agari(), "cannot hora: {}", state.brief_info());
            Event::Hora {
                actor,
                target: cans.target_actor,
                deltas: None,
                ura_markers: None,
            }
        }
        44 => {
            ensure!(cans.can_ryukyoku, "cannot ryukyoku: {}", state.brief_info());
            Event::Ryukyoku { deltas: None }
        }
        45 => Event::None,
        _ => bail!("invalid action {action}"),
    };
    Ok(ev)
}

#[pymethods]
impl SearchBoard {
    /// Builds a board from explicit tiles (mjai strings). Like `Board`, `yama`,
    /// `rinshan` and `dora_indicators` are popped from the back; the last
    /// element of `dora_indicators` is the first dora indicator.
    #[new]
    #[pyo3(signature = (*, kyoku, honba, kyotaku, scores, haipai, yama, rinshan, dora_indicators, ura_indicators))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        kyoku: u8,
        honba: u8,
        kyotaku: u8,
        scores: [i32; 4],
        haipai: [Vec<String>; 4],
        yama: Vec<String>,
        rinshan: Vec<String>,
        dora_indicators: Vec<String>,
        ura_indicators: Vec<String>,
    ) -> Result<Self> {
        let hands = haipai
            .iter()
            .map(|h| parse_tiles(h))
            .collect::<Result<Vec<_>>>()?;
        let haipai = array::from_fn(|i| {
            let mut out = [Tile::default(); 13];
            out.iter_mut().zip(&hands[i]).for_each(|(o, &t)| *o = t);
            out
        });
        ensure!(
            hands.iter().all(|h| h.len() == 13),
            "each haipai must have 13 tiles"
        );
        let yama = parse_tiles(&yama)?;
        let rinshan = parse_tiles(&rinshan)?;
        let dora_indicators = parse_tiles(&dora_indicators)?;
        let ura_indicators = parse_tiles(&ura_indicators)?;
        ensure!(
            yama.len() == 70,
            "yama must have 70 tiles, got {}",
            yama.len()
        );
        ensure!(rinshan.len() == 4, "rinshan must have 4 tiles");
        ensure!(
            dora_indicators.len() == 5 && ura_indicators.len() == 5,
            "need 5 dora and 5 ura indicators"
        );
        let board = Board {
            kyoku,
            honba,
            kyotaku,
            scores,
            haipai,
            yama,
            rinshan,
            dora_indicators,
            ura_indicators,
        };
        Self::from_board(board)
    }

    /// The same wall as the arena would deal for this seed and kyoku.
    #[staticmethod]
    #[pyo3(signature = (seed, *, kyoku, honba, kyotaku, scores))]
    fn from_seed(
        seed: (u64, u64),
        kyoku: u8,
        honba: u8,
        kyotaku: u8,
        scores: [i32; 4],
    ) -> Result<Self> {
        let mut board = Board {
            kyoku,
            honba,
            kyotaku,
            scores,
            ..Default::default()
        };
        board.init_from_seed(seed);
        Self::from_board(board)
    }

    /// Shanten of a 34-count hand (13 or 14 tiles minus 3 per meld).
    #[staticmethod]
    fn shanten(tehai: [u8; 34]) -> i8 {
        let len: u8 = tehai.iter().sum();
        shanten::calc_all(&tehai, len / 3)
    }

    fn copy(&self) -> Self {
        self.clone()
    }

    fn __copy__(&self) -> Self {
        self.clone()
    }

    /// Players that have to answer before the next `step`.
    fn actors(&self) -> Vec<u8> {
        if self.ended {
            return vec![];
        }
        self.state
            .agent_context()
            .player_states
            .iter()
            .enumerate()
            .filter(|(_, s)| s.last_cans().can_act())
            .map(|(i, _)| i as u8)
            .collect()
    }

    /// Returns `(obs, mask)` for `player`.
    #[pyo3(signature = (player, version, at_kan_select=false))]
    fn encode_obs<'py>(
        &self,
        player: u8,
        version: u32,
        at_kan_select: bool,
        py: Python<'py>,
    ) -> Result<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<bool>>)> {
        let (obs, mask) = self.player(player)?.encode_obs(version, at_kan_select);
        Ok((
            PyArray2::from_owned_array(py, obs),
            PyArray1::from_owned_array(py, mask),
        ))
    }

    /// Encodes `(obs, masks)` for many `(board, player)` pairs at once, in
    /// parallel and without the GIL. v4 observations are expensive (single
    /// player tables), so this is the main cost of a rollout step on CPU.
    #[staticmethod]
    fn encode_batch<'py>(
        boards: Vec<PyRef<'py, Self>>,
        players: Vec<u8>,
        version: u32,
        py: Python<'py>,
    ) -> Result<(Bound<'py, PyArray3<f32>>, Bound<'py, PyArray2<bool>>)> {
        ensure!(
            boards.len() == players.len(),
            "boards and players differ in length"
        );
        ensure!(!boards.is_empty(), "empty batch");
        let states = boards
            .iter()
            .zip(&players)
            .map(|(b, &p)| b.player(p))
            .collect::<Result<Vec<&PlayerState>>>()?;
        let encoded: Vec<_> = py.allow_threads(|| {
            states
                .par_iter()
                .map(|s| s.encode_obs(version, false))
                .collect()
        });
        let obs_views: Vec<_> = encoded.iter().map(|(o, _)| o.view()).collect();
        let mask_views: Vec<_> = encoded.iter().map(|(_, m)| m.view()).collect();
        let obs: Array3<f32> = stack(Axis(0), &obs_views)?;
        let masks: Array2<bool> = stack(Axis(0), &mask_views)?;
        Ok((
            PyArray3::from_owned_array(py, obs),
            PyArray2::from_owned_array(py, masks),
        ))
    }

    fn encode_oracle_obs<'py>(
        &self,
        player: u8,
        version: u32,
        py: Python<'py>,
    ) -> Result<Bound<'py, PyArray2<f32>>> {
        ensure!(player < 4);
        Ok(PyArray2::from_owned_array(
            py,
            self.state.encode_oracle_obs(player, version),
        ))
    }

    fn player_state(&self, player: u8) -> Result<PlayerState> {
        Ok(self.player(player)?.clone())
    }

    /// Sets `player`'s reaction from a Mortal action index.
    #[pyo3(signature = (player, action, kan_tile=None))]
    fn set_action(&mut self, player: u8, action: usize, kan_tile: Option<String>) -> Result<()> {
        let kan_tile = kan_tile
            .map(|s| Tile::from_str(&s).map_err(|e| anyhow!("{e:?}")))
            .transpose()?;
        let ev = action_to_event(self.player(player)?, action, kan_tile)?;
        self.reactions[player as usize] = EventExt::no_meta(ev);
        Ok(())
    }

    /// Sets `player`'s reaction from an mjai event (JSON string). Used to
    /// replay a recorded history.
    fn set_event(&mut self, player: u8, event: &str) -> Result<()> {
        ensure!(player < 4);
        let ev: Event = json::from_str(event)?;
        self.player(player)?.validate_reaction(&ev)?;
        self.reactions[player as usize] = EventExt::no_meta(ev);
        Ok(())
    }

    /// Applies the pending reactions and advances to the next decision.
    /// Returns `True` iff the kyoku has ended.
    fn step(&mut self) -> Result<bool> {
        ensure!(!self.ended, "kyoku already ended");
        let reactions = std::mem::take(&mut self.reactions);
        self.ended = matches!(self.state.poll(reactions)?, Poll::End);
        Ok(self.ended)
    }

    /// Full (omniscient) log of this kyoku as mjai JSON strings.
    fn log(&self) -> Result<Vec<String>> {
        self.state
            .agent_context()
            .log
            .iter()
            .map(|e| Ok(json::to_string(&e.event)?))
            .collect()
    }

    /// Number of events in the log; cheaper than `len(log())`.
    fn log_len(&self) -> usize {
        self.state.agent_context().log.len()
    }

    /// `(scores, can_renchan, has_hora, has_abortive_ryukyoku, kyotaku_left)`
    /// once the kyoku has ended (scores include the kyoku deltas).
    fn result(&self) -> Result<([i32; 4], bool, bool, bool, u8)> {
        ensure!(self.ended, "kyoku has not ended");
        let r = self.state.end();
        Ok((
            r.scores,
            r.can_renchan,
            r.has_hora,
            r.has_abortive_ryukyoku,
            r.kyotaku_left,
        ))
    }
}
