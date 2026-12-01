// SPDX-License-Identifier: GPL-3.0-only
// Rust translation of MicroRTS rts/{GameState,UnitAction,PlayerAction,units/*}.
// Upstream authors and pinned revision are recorded in THIRD_PARTY_NOTICES.md.
//! Native competition MicroRTS (UTT v2, cancel-both conflicts, full observation).
//! Ordered units and assignments intentionally preserve Java's execution order.

use serde::{Deserialize, Serialize};

pub const ENGINE_REVISION: &str = "9826cc3fff5257e68d04498101d355efb4922d62";
pub const MASK_SIZE: usize = 79;
pub type VectorOrder = [i32; 8];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Kind {
    Resource,
    Base,
    Barracks,
    Worker,
    Light,
    Heavy,
    Ranged,
}
impl Kind {
    pub const ALL: [Self; 7] = [
        Self::Resource,
        Self::Base,
        Self::Barracks,
        Self::Worker,
        Self::Light,
        Self::Heavy,
        Self::Ranged,
    ];
    pub fn id(self) -> usize {
        self as usize
    }
    pub fn cost(self) -> i32 {
        [1, 10, 5, 1, 2, 3, 2][self.id()]
    }
    pub fn hp(self) -> i32 {
        [1, 10, 4, 1, 4, 8, 1][self.id()]
    }
    pub fn produce_time(self) -> i32 {
        [10, 200, 100, 50, 80, 120, 100][self.id()]
    }
    pub fn move_time(self) -> i32 {
        [10, 10, 10, 10, 8, 10, 10][self.id()]
    }
    pub fn damage(self) -> i32 {
        [1, 1, 1, 1, 2, 4, 1][self.id()]
    }
    pub fn mobile(self) -> bool {
        self.id() >= 3
    }
    pub fn range(self) -> i32 {
        if self == Self::Ranged { 3 } else { 1 }
    }
    pub fn produces(self) -> &'static [Self] {
        match self {
            Self::Base => &[Self::Worker],
            Self::Barracks => &[Self::Light, Self::Heavy, Self::Ranged],
            Self::Worker => &[Self::Base, Self::Barracks],
            _ => &[],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Unit {
    #[serde(rename = "ID")]
    pub id: i64,
    #[serde(rename = "type")]
    pub kind: Kind,
    pub player: i32,
    pub x: i32,
    pub y: i32,
    pub resources: i32,
    pub hitpoints: i32,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Player {
    #[serde(rename = "ID")]
    pub id: i32,
    pub resources: i32,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhysicalState {
    pub width: usize,
    pub height: usize,
    pub terrain: String,
    pub players: [Player; 2],
    pub units: Vec<Unit>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Action {
    #[serde(rename = "type")]
    pub kind: i32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameter: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y: Option<i32>,
    #[serde(rename = "unitType", default, skip_serializing_if = "Option::is_none")]
    pub unit_type: Option<Kind>,
}
impl Action {
    pub fn validate(&self) -> Result<(), String> {
        match self.kind {
            0 => {}
            1..=3 if self.parameter.is_some_and(|d| (0..4).contains(&d)) => {}
            4 if self.parameter.is_some_and(|d| (0..4).contains(&d))
                && self.unit_type.is_some() => {}
            5 if self.x.is_some() && self.y.is_some() => {}
            _ => return Err("invalid action fields".into()),
        }
        Ok(())
    }
    pub fn wait(duration: i32) -> Self {
        Self::direction(0, duration)
    }
    pub fn direction(kind: i32, parameter: i32) -> Self {
        Self {
            kind,
            parameter: Some(parameter),
            x: None,
            y: None,
            unit_type: None,
        }
    }
    pub fn attack(x: i32, y: i32) -> Self {
        Self {
            kind: 5,
            parameter: None,
            x: Some(x),
            y: Some(y),
            unit_type: None,
        }
    }
    pub fn produce(direction: i32, kind: Kind) -> Self {
        Self {
            unit_type: Some(kind),
            ..Self::direction(4, direction)
        }
    }
    pub fn eta(&self, u: &Unit) -> i32 {
        match self.kind {
            0 => self.parameter.unwrap_or(-1),
            1 | 3 => u.kind.move_time(),
            2 => {
                if u.kind == Kind::Worker {
                    20
                } else {
                    10
                }
            }
            4 => self.unit_type.unwrap().produce_time(),
            5 => {
                if u.kind.mobile() {
                    5
                } else {
                    10
                }
            }
            _ => 0,
        }
    }
    pub fn vector(&self, u: &Unit, width: usize) -> VectorOrder {
        let mut row = [0; 8];
        row[0] = u.x + u.y * width as i32;
        row[1] = self.kind;
        match self.kind {
            1 => row[2] = self.parameter.unwrap(),
            2 => row[3] = self.parameter.unwrap(),
            3 => row[4] = self.parameter.unwrap(),
            4 => {
                row[5] = self.parameter.unwrap();
                row[6] = self.unit_type.unwrap().id() as i32;
            }
            5 => row[7] = (self.y.unwrap() - u.y + 3) * 7 + self.x.unwrap() - u.x + 3,
            _ => {}
        }
        row
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Assignment {
    #[serde(rename = "ID")]
    pub id: i64,
    pub time: i32,
    pub action: Action,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GameState {
    pub time: i32,
    pub pgs: PhysicalState,
    pub actions: Vec<Assignment>,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Game {
    #[serde(rename = "nextUnitId")]
    pub next_unit_id: i64,
    #[serde(rename = "gameState")]
    pub state: GameState,
}

#[derive(Default, Clone)]
struct Usage {
    positions: Vec<i32>,
    resources: [i32; 2],
}
impl Usage {
    fn merge(&mut self, other: &Self) {
        self.positions.extend(&other.positions);
        for p in 0..2 {
            self.resources[p] += other.resources[p];
        }
    }
    fn consistent(&self, other: &Self, game: &Game) -> bool {
        !self.positions.iter().any(|x| other.positions.contains(x))
            && (0..2).all(|p| {
                // MicroRTS checks only players charged by the other usage.
                // The direction of consistentWith matters during vector decoding.
                let total = self.resources[p] + other.resources[p];
                other.resources[p] == 0
                    || total <= 0
                    || total <= game.state.pgs.players[p].resources
            })
    }
}

impl Game {
    pub fn from_xml(xml: &str) -> Result<Self, String> {
        let doc = roxmltree::Document::parse(xml).map_err(|e| e.to_string())?;
        let root = doc.root_element();
        let attr = |node: roxmltree::Node, name: &str| -> Result<i32, String> {
            node.attribute(name)
                .ok_or_else(|| format!("missing {name}"))?
                .parse()
                .map_err(|_| format!("invalid {name}"))
        };
        let width = attr(root, "width")? as usize;
        let height = attr(root, "height")? as usize;
        if width == 0 || height == 0 || width > 128 || height > 128 {
            return Err("map dimensions must be 1..128".into());
        }
        let terrain = root
            .children()
            .find(|n| n.has_tag_name("terrain"))
            .and_then(|n| n.text())
            .ok_or("missing terrain")?
            .trim()
            .to_string();
        if terrain.len() != width * height || !terrain.bytes().all(|b| b == b'0' || b == b'1') {
            return Err("invalid terrain".into());
        }
        let mut players = [
            Player {
                id: 0,
                resources: 0,
            },
            Player {
                id: 1,
                resources: 0,
            },
        ];
        let mut units = Vec::new();
        for n in root.descendants().filter(|n| n.is_element()) {
            if n.has_tag_name("rts.Player") {
                let p = attr(n, "ID")?;
                if !(0..2).contains(&p) {
                    return Err("expected players 0 and 1".into());
                }
                players[p as usize].resources = attr(n, "resources")?;
            }
            if n.has_tag_name("rts.units.Unit") {
                let kind: Kind = serde_json::from_value(serde_json::Value::String(
                    n.attribute("type").ok_or("missing type")?.to_string(),
                ))
                .map_err(|e| e.to_string())?;
                units.push(Unit {
                    id: n
                        .attribute("ID")
                        .ok_or("missing ID")?
                        .parse()
                        .map_err(|_| "invalid ID")?,
                    kind,
                    player: attr(n, "player")?,
                    x: attr(n, "x")?,
                    y: attr(n, "y")?,
                    resources: attr(n, "resources")?,
                    hitpoints: n
                        .attribute("hitpoints")
                        .map_or(Ok(kind.hp()), |x| x.parse().map_err(|_| "invalid hp"))?,
                });
            }
        }
        let game = Self {
            next_unit_id: units.iter().map(|u| u.id + 1).max().unwrap_or(0),
            state: GameState {
                time: 0,
                pgs: PhysicalState {
                    width,
                    height,
                    terrain,
                    players,
                    units,
                },
                actions: Vec::new(),
            },
        };
        game.validate()?;
        Ok(game)
    }
    pub fn validate(&self) -> Result<(), String> {
        let p = &self.state.pgs;
        if p.width == 0
            || p.height == 0
            || p.width > 128
            || p.height > 128
            || p.terrain.len() != p.width * p.height
            || !p.terrain.bytes().all(|b| b == b'0' || b == b'1')
        {
            return Err("invalid map".into());
        }
        if self.state.time < 0
            || p.players
                .iter()
                .enumerate()
                .any(|(i, p)| p.id != i as i32 || p.resources < 0)
        {
            return Err("invalid time or player inventory".into());
        }
        for (i, u) in p.units.iter().enumerate() {
            if !(-1..=1).contains(&u.player)
                || u.hitpoints <= 0
                || self.cell(u.x, u.y).is_none()
                || p.units[..i]
                    .iter()
                    .any(|v| v.id == u.id || (v.x == u.x && v.y == u.y))
            {
                return Err("invalid/duplicate unit".into());
            }
        }
        if p.units.iter().any(|u| u.id >= self.next_unit_id) {
            return Err("nextUnitId must exceed all unit IDs".into());
        }
        for (i, a) in self.state.actions.iter().enumerate() {
            if self.unit(a.id).is_none() || self.state.actions[..i].iter().any(|b| b.id == a.id) {
                return Err("invalid assignment".into());
            }
            a.action.validate()?;
            if a.action.kind == 1 || a.action.kind == 4 {
                let unit = self.unit(a.id).unwrap();
                let (x, y) = Self::adjacent(unit, a.action.parameter.unwrap());
                if self.cell(x, y).is_none() {
                    return Err("pending destination outside map".into());
                }
            }
            if self.unit(a.id).is_some_and(|u| u.player < 0) {
                return Err("neutral units cannot receive actions".into());
            }
        }
        Ok(())
    }
    pub fn cell(&self, x: i32, y: i32) -> Option<usize> {
        if x >= 0 && y >= 0 && x < self.state.pgs.width as i32 && y < self.state.pgs.height as i32 {
            Some(x as usize + y as usize * self.state.pgs.width)
        } else {
            None
        }
    }
    fn adjacent(u: &Unit, d: i32) -> (i32, i32) {
        let (dx, dy) = match d {
            0 => (0, -1),
            1 => (1, 0),
            2 => (0, 1),
            3 => (-1, 0),
            _ => (0, 0),
        };
        (u.x + dx, u.y + dy)
    }
    pub fn unit(&self, id: i64) -> Option<&Unit> {
        self.state.pgs.units.iter().find(|u| u.id == id)
    }
    fn at(&self, x: i32, y: i32) -> Option<&Unit> {
        self.state.pgs.units.iter().find(|u| u.x == x && u.y == y)
    }
    fn assignment(&self, id: i64) -> Option<&Assignment> {
        self.state.actions.iter().find(|a| a.id == id)
    }
    fn usage(&self, u: &Unit, a: &Action) -> Usage {
        let mut r = Usage::default();
        if a.kind == 1 || a.kind == 4 {
            let (x, y) = Self::adjacent(u, a.parameter.unwrap());
            // Reservation precedes issueSafe's physical legality checks. Java
            // retains even out-of-board destinations as signed linear indices;
            // left/right edge commands can alias another row's valid cell.
            r.positions.push(x + y * self.state.pgs.width as i32);
        }
        if a.kind == 4 && u.player >= 0 {
            r.resources[u.player as usize] = a.unit_type.unwrap().cost();
        }
        r
    }
    fn reserved(&self) -> Usage {
        let mut r = Usage::default();
        for a in &self.state.actions {
            if let Some(u) = self.unit(a.id) {
                r.merge(&self.usage(u, &a.action));
            }
        }
        r
    }
    /// Unit.getUnitActions, including its physical-occupancy-only legality.
    /// `rai` additionally applies GameStateWrapper reservation/move-away filters.
    pub fn legal(&self, u: &Unit, rai: bool, none_duration: i32) -> Vec<Action> {
        let mut result = Vec::new();
        if u.player < 0 {
            return result;
        }
        if u.kind.mobile() {
            for enemy in &self.state.pgs.units {
                let dx = enemy.x - u.x;
                let dy = enemy.y - u.y;
                if enemy.player >= 0
                    && enemy.player != u.player
                    && dx * dx + dy * dy <= u.kind.range().pow(2)
                {
                    let moving_away = rai
                        && self.assignment(enemy.id).is_some_and(|a| {
                            a.action.kind == 1 && a.time + a.action.eta(enemy) - self.state.time < 5
                        });
                    if !moving_away {
                        result.push(Action::attack(enemy.x, enemy.y));
                    }
                }
            }
            if u.kind.range() == 1 {
                result.sort_by_key(|a| match (a.x.unwrap() - u.x, a.y.unwrap() - u.y) {
                    (0, -1) => 0,
                    (1, 0) => 1,
                    (0, 1) => 2,
                    (-1, 0) => 3,
                    _ => 4,
                });
            }
        }
        for d in 0..4 {
            let (x, y) = Self::adjacent(u, d);
            if let Some(v) = self.at(x, y) {
                if u.kind == Kind::Worker && u.resources == 0 && v.kind == Kind::Resource {
                    result.push(Action::direction(2, d));
                }
                if u.kind == Kind::Worker
                    && u.resources > 0
                    && v.kind == Kind::Base
                    && v.player == u.player
                {
                    result.push(Action::direction(3, d));
                }
            }
        }
        let base = if rai {
            self.reserved()
        } else {
            Usage::default()
        };
        for &kind in u.kind.produces() {
            if self.state.pgs.players[u.player as usize].resources
                >= kind.cost() + base.resources[u.player as usize]
            {
                for d in 0..4 {
                    let (x, y) = Self::adjacent(u, d);
                    if self
                        .cell(x, y)
                        .is_some_and(|pos| self.state.pgs.terrain.as_bytes()[pos] == b'0')
                        && self.at(x, y).is_none()
                    {
                        let a = Action::produce(d, kind);
                        if !rai || self.usage(u, &a).consistent(&base, self) {
                            result.push(a);
                        }
                    }
                }
            }
        }
        if u.kind.mobile() {
            for d in 0..4 {
                let (x, y) = Self::adjacent(u, d);
                if self
                    .cell(x, y)
                    .is_some_and(|pos| self.state.pgs.terrain.as_bytes()[pos] == b'0')
                    && self.at(x, y).is_none()
                {
                    let a = Action::direction(1, d);
                    if !rai || self.usage(u, &a).consistent(&base, self) {
                        result.push(a);
                    }
                }
            }
        }
        result.push(Action::wait(none_duration));
        result
    }
    pub fn masks(&self, player: i32, rai: bool) -> Vec<u8> {
        let mut masks = vec![0; self.state.pgs.width * self.state.pgs.height * MASK_SIZE];
        for u in &self.state.pgs.units {
            if u.player != player || self.assignment(u.id).is_some() {
                continue;
            }
            let offset = self.cell(u.x, u.y).unwrap() * MASK_SIZE;
            masks[offset] = 1;
            for a in self.legal(u, rai, 1) {
                masks[offset + 1 + a.kind as usize] = 1;
                let factor = match a.kind {
                    1 => Some(6 + a.parameter.unwrap() as usize),
                    2 => Some(10 + a.parameter.unwrap() as usize),
                    3 => Some(14 + a.parameter.unwrap() as usize),
                    4 => {
                        masks[offset + 1 + 22 + a.unit_type.unwrap().id()] = 1;
                        Some(18 + a.parameter.unwrap() as usize)
                    }
                    5 => {
                        Some(29 + ((a.y.unwrap() - u.y + 3) * 7 + a.x.unwrap() - u.x + 3) as usize)
                    }
                    _ => None,
                };
                if let Some(f) = factor {
                    masks[offset + 1 + f] = 1;
                }
            }
        }
        masks
    }
    pub fn planes(&self, player: i32, rai: bool) -> Vec<i32> {
        let cells = self.state.pgs.width * self.state.pgs.height;
        let mut planes = vec![0; 6 * cells];
        for (i, b) in self.state.pgs.terrain.bytes().enumerate() {
            planes[5 * cells + i] = i32::from(b - b'0');
        }
        for u in &self.state.pgs.units {
            let i = self.cell(u.x, u.y).unwrap();
            planes[i] = u.hitpoints;
            planes[cells + i] = u.resources;
            planes[2 * cells + i] = if u.player < 0 {
                0
            } else {
                (u.player + player) % 2 + 1
            };
            planes[3 * cells + i] = u.kind.id() as i32 + 1;
            planes[4 * cells + i] = self.assignment(u.id).map_or(0, |a| a.action.kind);
        }
        if rai {
            // The RAI wrapper emits a Java byte array and its Python adapter
            // decodes those fields as unsigned bytes, unlike GridNet's int planes.
            for value in &mut planes[..5 * cells] {
                *value &= 255;
            }
            for pos in self.reserved().positions {
                let pos = pos as usize;
                for f in 0..5 {
                    planes[f * cells + pos] = 0;
                }
                planes[3 * cells + pos] = 8;
            }
        }
        planes
    }
    fn decode(&self, u: &Unit, row: &VectorOrder) -> Result<Action, String> {
        Ok(match row[1] {
            0 => Action {
                parameter: None,
                ..Action::wait(-1)
            },
            1..=3 => {
                let d = row[(row[1] + 1) as usize];
                if !(0..4).contains(&d) {
                    return Err("direction outside 0..4".into());
                }
                Action::direction(row[1], d)
            }
            4 => {
                if !(0..4).contains(&row[5]) || !(0..7).contains(&row[6]) {
                    return Err("invalid production".into());
                }
                Action::produce(row[5], Kind::ALL[row[6] as usize])
            }
            5 => {
                if !(0..49).contains(&row[7]) {
                    return Err("attack outside 7x7 window".into());
                }
                Action::attack(u.x + row[7] % 7 - 3, u.y + row[7] / 7 - 3)
            }
            _ => return Err("action type outside 0..6".into()),
        })
    }
    /// GridNet's vector decoder: reservations are accumulated per player before
    /// either side's orders are issued. Omitted idle units receive a one-tick wait.
    pub fn vector_actions(
        &self,
        player: i32,
        rows: &[VectorOrder],
    ) -> Result<Vec<(i64, Action)>, String> {
        let mut usage = self.reserved();
        let mut actions = Vec::new();
        for row in rows {
            if row[0] < 0 || row[0] as usize >= self.state.pgs.width * self.state.pgs.height {
                return Err("source outside map".into());
            }
            let x = row[0] % self.state.pgs.width as i32;
            let y = row[0] / self.state.pgs.width as i32;
            if let Some(u) = self.at(x, y) {
                if u.player == player && self.assignment(u.id).is_none() {
                    if actions.iter().any(|(id, _)| *id == u.id) {
                        return Err("duplicate source unit".into());
                    }
                    let a = self.decode(u, row)?;
                    let r = self.usage(u, &a);
                    if r.consistent(&usage, self) {
                        usage.merge(&r);
                        actions.push((u.id, a));
                    }
                }
            }
        }
        for u in &self.state.pgs.units {
            if u.player == player
                && self.assignment(u.id).is_none()
                && !actions.iter().any(|(id, _)| *id == u.id)
            {
                actions.push((u.id, Action::wait(1)));
            }
        }
        Ok(actions)
    }
    /// Native issueSafe + cycle. Both action lists are validated against the
    /// physical pre-tick board; conflict handling follows Java's insertion order.
    pub fn step(&mut self, orders: [Vec<VectorOrder>; 2]) -> Result<(), String> {
        if self.terminal() {
            return Err("match is over; reset before stepping".into());
        }
        let a0 = self.vector_actions(0, &orders[0])?;
        let a1 = self.vector_actions(1, &orders[1])?;
        self.issue_safe(a0);
        self.issue_safe(a1);
        self.cycle();
        Ok(())
    }
    pub fn issue_safe(&mut self, actions: Vec<(i64, Action)>) {
        let checked: Vec<_> = actions
            .into_iter()
            .map(|(id, a)| {
                let u = self.unit(id).unwrap();
                let duration = a.eta(u);
                let valid = self.legal(u, false, duration).contains(&a) || a.kind == 0;
                (id, if valid { a } else { Action::wait(duration) })
            })
            .collect();
        for (id, mut a) in checked {
            let u = self.unit(id).unwrap().clone();
            let ru = self.usage(&u, &a);
            for index in 0..self.state.actions.len() {
                let old = &self.state.actions[index];
                let old_u = self.unit(old.id).unwrap();
                if !self.usage(old_u, &old.action).consistent(&ru, self) {
                    if old.time == self.state.time {
                        let duration = old.action.eta(old_u).min(a.eta(&u));
                        self.state.actions[index].action = Action::wait(duration);
                        a = Action::wait(duration);
                    } else {
                        a = Action {
                            parameter: None,
                            ..Action::wait(-1)
                        };
                    }
                }
            }
            let assignment = Assignment {
                id,
                time: self.state.time,
                action: a,
            };
            if let Some(old) = self.state.actions.iter_mut().find(|a| a.id == id) {
                *old = assignment;
            } else {
                self.state.actions.push(assignment);
            }
        }
    }
    fn remove(&mut self, id: i64) {
        self.state.pgs.units.retain(|u| u.id != id);
        self.state.actions.retain(|a| a.id != id);
    }
    pub fn cycle(&mut self) {
        self.state.time += 1;
        // Capture references' values before execution. A unit killed earlier in
        // this completion list still executes, exactly as Java does.
        let ready: Vec<_> = self
            .state
            .actions
            .iter()
            .filter_map(|a| {
                let u = self.unit(a.id)?;
                (a.time + a.action.eta(u) <= self.state.time).then(|| (u.clone(), a.action.clone()))
            })
            .collect();
        for (mut actor, a) in ready {
            self.state.actions.retain(|pending| pending.id != actor.id);
            // The Java reference is the live unit object, so preceding completions
            // may have changed its cargo or position even if it was removed.
            if let Some(live) = self.unit(actor.id) {
                actor = live.clone();
            }
            match a.kind {
                1 => {
                    let (x, y) = Self::adjacent(&actor, a.parameter.unwrap());
                    if let Some(u) = self.state.pgs.units.iter_mut().find(|u| u.id == actor.id) {
                        u.x = x;
                        u.y = y;
                    }
                }
                5 => {
                    if let Some(target) = self.at(a.x.unwrap(), a.y.unwrap()) {
                        let id = target.id;
                        let u = self
                            .state
                            .pgs
                            .units
                            .iter_mut()
                            .find(|u| u.id == id)
                            .unwrap();
                        u.hitpoints -= actor.kind.damage();
                        if u.hitpoints <= 0 {
                            self.remove(id);
                        }
                    }
                }
                2 => {
                    let (x, y) = Self::adjacent(&actor, a.parameter.unwrap());
                    if actor.kind == Kind::Worker && actor.resources == 0 {
                        if let Some(target) = self.at(x, y).filter(|u| u.kind == Kind::Resource) {
                            let id = target.id;
                            let resource = self
                                .state
                                .pgs
                                .units
                                .iter_mut()
                                .find(|u| u.id == id)
                                .unwrap();
                            resource.resources -= 1;
                            if resource.resources <= 0 {
                                self.remove(id);
                            }
                            if let Some(u) =
                                self.state.pgs.units.iter_mut().find(|u| u.id == actor.id)
                            {
                                u.resources = 1;
                            }
                        }
                    }
                }
                3 => {
                    let (x, y) = Self::adjacent(&actor, a.parameter.unwrap());
                    if actor.resources > 0 && self.at(x, y).is_some_and(|u| u.kind == Kind::Base) {
                        self.state.pgs.players[actor.player as usize].resources += actor.resources;
                        if let Some(u) = self.state.pgs.units.iter_mut().find(|u| u.id == actor.id)
                        {
                            u.resources = 0;
                        }
                    }
                }
                4 => {
                    let kind = a.unit_type.unwrap();
                    let (x, y) = Self::adjacent(&actor, a.parameter.unwrap());
                    let id = self.next_unit_id;
                    self.next_unit_id += 1;
                    if self.state.pgs.players[actor.player as usize].resources >= kind.cost() {
                        self.state.pgs.units.push(Unit {
                            id,
                            kind,
                            player: actor.player,
                            x,
                            y,
                            resources: 0,
                            hitpoints: kind.hp(),
                        });
                        self.state.pgs.players[actor.player as usize].resources -= kind.cost();
                    }
                }
                _ => {}
            }
        }
    }
    pub fn terminal(&self) -> bool {
        !(0..2).all(|p| self.state.pgs.units.iter().any(|u| u.player == p))
    }
    pub fn winner(&self) -> i32 {
        let p0 = self.state.pgs.units.iter().any(|u| u.player == 0);
        let p1 = self.state.pgs.units.iter().any(|u| u.player == 1);
        match (p0, p1) {
            (true, false) => 0,
            (false, true) => 1,
            _ => -1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn game(units: Vec<Unit>) -> Game {
        Game {
            next_unit_id: units.iter().map(|u| u.id + 1).max().unwrap_or(0),
            state: GameState {
                time: 0,
                pgs: PhysicalState {
                    width: 5,
                    height: 5,
                    terrain: "0".repeat(25),
                    players: [
                        Player {
                            id: 0,
                            resources: 20,
                        },
                        Player {
                            id: 1,
                            resources: 20,
                        },
                    ],
                    units,
                },
                actions: vec![],
            },
        }
    }
    fn unit(id: i64, kind: Kind, player: i32, x: i32, y: i32) -> Unit {
        Unit {
            id,
            kind,
            player,
            x,
            y,
            resources: 0,
            hitpoints: kind.hp(),
        }
    }
    #[test]
    fn action_enumeration_preserves_cardinal_order() {
        let g = game(vec![
            unit(0, Kind::Worker, 0, 2, 2),
            unit(1, Kind::Heavy, 1, 2, 3),
            unit(2, Kind::Heavy, 1, 2, 1),
            unit(3, Kind::Heavy, 1, 1, 2),
            unit(4, Kind::Heavy, 1, 3, 2),
        ]);
        let attacks: Vec<_> = g
            .legal(g.unit(0).unwrap(), false, 10)
            .into_iter()
            .filter(|a| a.kind == 5)
            .map(|a| (a.x.unwrap(), a.y.unwrap()))
            .collect();
        assert_eq!(attacks, vec![(2, 1), (3, 2), (2, 3), (1, 2)]);
    }
    #[test]
    fn malformed_joint_order_does_not_advance_either_seat() {
        let mut g = game(vec![
            unit(0, Kind::Worker, 0, 1, 1),
            unit(1, Kind::Worker, 1, 3, 3),
        ]);
        let before = g.clone();
        assert!(
            g.step([
                vec![[6, 1, 1, 0, 0, 0, 0, 0]],
                vec![[18, 99, 0, 0, 0, 0, 0, 0]]
            ])
            .is_err()
        );
        assert_eq!(g, before);
    }
    #[test]
    fn resource_consistency_preserves_java_call_direction() {
        let mut g = game(vec![]);
        g.state.pgs.players[0].resources = 0;
        let requested = Usage {
            resources: [10, 0],
            ..Usage::default()
        };
        let empty = Usage::default();
        assert!(requested.consistent(&empty, &g));
        assert!(!empty.consistent(&requested, &g));
    }
    #[test]
    fn fine_tuned_table_uses_actor_specific_illegal_action_duration() {
        assert_eq!(
            (
                Kind::Heavy.hp(),
                Kind::Heavy.cost(),
                Kind::Heavy.move_time()
            ),
            (8, 3, 10)
        );
        assert_eq!(Action::attack(0, 0).eta(&unit(0, Kind::Base, 0, 1, 1)), 10);
        assert_eq!(
            Action::direction(2, 0).eta(&unit(1, Kind::Worker, 0, 1, 1)),
            20
        );
        assert_eq!(
            Action::produce(0, Kind::Base).eta(&unit(1, Kind::Worker, 0, 1, 1)),
            200
        );
    }
}
