// SPDX-License-Identifier: GPL-3.0-only
use micro_rts_engine::{Game, VectorOrder};
use pyo3::{exceptions::PyValueError, prelude::*};

type View = (Vec<i32>, Vec<u8>);
type Frame = (i32, bool, i32, [View; 2]);
fn error(e: impl ToString) -> PyErr {
    PyValueError::new_err(e.to_string())
}

#[pyclass(module = "micro_rts_rs._native")]
pub struct CoreMicroRTS {
    initial: Game,
    game: Game,
    rai: bool,
}
impl CoreMicroRTS {
    fn frame(&self) -> Frame {
        (
            self.game.state.time,
            self.game.terminal(),
            self.game.winner(),
            [0, 1].map(|p| (self.game.planes(p, self.rai), self.game.masks(p, self.rai))),
        )
    }
}

#[pyclass(module = "micro_rts_rs._native")]
struct CoreMicroRTSBatch {
    games: Vec<CoreMicroRTS>,
}
#[pymethods]
impl CoreMicroRTSBatch {
    #[new]
    #[pyo3(signature=(xml,size,rai=false))]
    fn new(xml: &str, size: usize, rai: bool) -> PyResult<Self> {
        if size == 0 {
            return Err(error("batch size must be positive"));
        }
        let initial = Game::from_xml(xml).map_err(error)?;
        Ok(Self {
            games: (0..size)
                .map(|_| CoreMicroRTS {
                    initial: initial.clone(),
                    game: initial.clone(),
                    rai,
                })
                .collect(),
        })
    }
    #[pyo3(signature=(index=None))]
    fn reset(&mut self, index: Option<usize>) -> PyResult<Vec<Frame>> {
        if let Some(i) = index {
            let game = self
                .games
                .get_mut(i)
                .ok_or_else(|| error("batch index outside range"))?;
            Ok(vec![game.reset()])
        } else {
            Ok(self.games.iter_mut().map(CoreMicroRTS::reset).collect())
        }
    }
    fn step(&mut self, py: Python<'_>, orders: Vec<[Vec<VectorOrder>; 2]>) -> PyResult<Vec<Frame>> {
        py.detach(|| {
            if orders.len() != self.games.len() {
                return Err(error("expected orders for every batch slot"));
            }
            // Validate every slot before mutating any match.
            for (game, rows) in self.games.iter().zip(&orders) {
                if game.game.terminal() {
                    return Err(error("reset finished batch slots before stepping"));
                }
                for (p, seat) in rows.iter().enumerate() {
                    game.game.vector_actions(p as i32, seat).map_err(error)?;
                }
            }
            self.games
                .iter_mut()
                .zip(orders)
                .map(|(game, rows)| {
                    game.game.step(rows).map_err(error)?;
                    Ok(game.frame())
                })
                .collect()
        })
    }
    fn snapshots(&self) -> PyResult<Vec<String>> {
        self.games.iter().map(|game| game.snapshot()).collect()
    }
}
#[pymethods]
impl CoreMicroRTS {
    #[new]
    #[pyo3(signature=(xml, rai=false))]
    fn new(xml: &str, rai: bool) -> PyResult<Self> {
        let game = Game::from_xml(xml).map_err(error)?;
        Ok(Self {
            initial: game.clone(),
            game,
            rai,
        })
    }
    fn reset(&mut self) -> Frame {
        self.game = self.initial.clone();
        self.frame()
    }
    fn observe(&self) -> Frame {
        self.frame()
    }
    fn step(&mut self, py: Python<'_>, orders: [Vec<VectorOrder>; 2]) -> PyResult<Frame> {
        py.detach(|| {
            self.game.step(orders).map_err(error)?;
            Ok(self.frame())
        })
    }
    fn snapshot(&self) -> PyResult<String> {
        serde_json::to_string(&self.game).map_err(error)
    }
    fn prepare_actions(&self, player: i32, orders: Vec<VectorOrder>) -> PyResult<String> {
        if !(0..2).contains(&player) {
            return Err(error("expected player 0 or 1"));
        }
        let actions: Vec<_> = self
            .game
            .vector_actions(player, &orders)
            .map_err(error)?
            .into_iter()
            .map(|(id, action)| micro_rts_engine::Assignment {
                id,
                time: self.game.state.time,
                action,
            })
            .collect();
        serde_json::to_string(&actions).map_err(error)
    }
    fn benchmark_actions(
        &self,
        py: Python<'_>,
        document: &str,
        repeats: usize,
    ) -> PyResult<(f64, String)> {
        let trace: Vec<[Vec<micro_rts_engine::Assignment>; 2]> =
            serde_json::from_str(document).map_err(error)?;
        if repeats == 0 || trace.is_empty() {
            return Err(error("expected a nonempty replay and repetitions"));
        }
        // Validate the entire trusted replay once before timing the simulation.
        let mut check = self.game.clone();
        for step in &trace {
            for (p, seat) in step.iter().enumerate() {
                for a in seat {
                    a.action.validate().map_err(error)?;
                    if check.unit(a.id).is_none_or(|u| u.player != p as i32) {
                        return Err(error("invalid replay actor"));
                    }
                }
                check.issue_safe(seat.iter().map(|a| (a.id, a.action.clone())).collect());
            }
            check.cycle();
        }
        py.detach(|| {
            let start = std::time::Instant::now();
            let mut last = self.game.clone();
            for _ in 0..repeats {
                let mut game = self.game.clone();
                for step in &trace {
                    for seat in step {
                        game.issue_safe(seat.iter().map(|a| (a.id, a.action.clone())).collect());
                    }
                    game.cycle();
                }
                last = game;
            }
            Ok((
                start.elapsed().as_secs_f64(),
                serde_json::to_string(&last).map_err(error)?,
            ))
        })
    }
    fn load(&mut self, document: &str) -> PyResult<Frame> {
        let game: Game = serde_json::from_str(document).map_err(error)?;
        game.validate().map_err(error)?;
        self.game = game;
        Ok(self.frame())
    }
    fn clone_match(&self) -> Self {
        Self {
            initial: self.initial.clone(),
            game: self.game.clone(),
            rai: self.rai,
        }
    }
    fn dimensions(&self) -> (usize, usize) {
        (self.game.state.pgs.width, self.game.state.pgs.height)
    }
    /// Step exact PlayerActions. An external Java AI can consume global IDs
    /// while constructing temporary search units. Replay only that pre-issue
    /// allocation delta, never the reference engine's post-cycle allocator.
    #[pyo3(signature=(document,*,reserved_unit_ids=0))]
    fn step_actions(&mut self, document: &str, reserved_unit_ids: i64) -> PyResult<Frame> {
        let actions: [Vec<micro_rts_engine::Assignment>; 2] =
            serde_json::from_str(document).map_err(error)?;
        if self.game.terminal() {
            return Err(error("match is over; reset before stepping"));
        }
        if reserved_unit_ids < 0 {
            return Err(error("reserved unit IDs must be nonnegative"));
        }
        let next_unit_id = self
            .game
            .next_unit_id
            .checked_add(reserved_unit_ids)
            .ok_or_else(|| error("unit ID allocator overflow"))?;
        for (player, seat) in actions.iter().enumerate() {
            for a in seat {
                a.action.validate().map_err(error)?;
                if self
                    .game
                    .unit(a.id)
                    .is_none_or(|u| u.player != player as i32)
                {
                    return Err(error("invalid action owner"));
                }
            }
        }
        self.game.next_unit_id = next_unit_id;
        for seat in actions {
            self.game
                .issue_safe(seat.into_iter().map(|a| (a.id, a.action)).collect());
        }
        self.game.cycle();
        Ok(self.frame())
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<CoreMicroRTS>()?;
    module.add_class::<CoreMicroRTSBatch>()?;
    module.add(
        "COMPETITION_ENGINE_REVISION",
        micro_rts_engine::ENGINE_REVISION,
    )?;
    Ok(())
}
