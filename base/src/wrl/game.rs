use std::collections::BTreeSet;
use std::fmt::Debug;
use std::mem::{replace, swap};
use std::rc::Rc;
use std::sync::LazyLock;

use rand::{Rng, SeedableRng};
use thin_vec::ThinVec;

use crate::flags;
use crate::base::glyph::{Color, Glyph, Buffer};
use crate::base::lighting::Lighting;
use crate::base::pathing::Status;
use crate::base::point::{Bound, Delta, DeltaLOS, LOS, Matrix, Point, dirs};
use crate::base::util::{HashMap, HashSet, RNG, sample, weighted};
use crate::base::vision::{INITIAL_VISIBILITY, VISIBILITY_LOSSES, Vision, VisionArgs};

use super::actor::{Actor, ActorArgs, ActorMap, AttackTarget, Command, Individual, EID, Teammate};
use super::ai::{AIEnv, AIState, Update};
use super::dex::{Attack, Range, Species};
use super::debug::DebugFile;
use super::effect::{CB, Effect, Frame, FT, Particle, ParticleData, self};
use super::event::{Call, Location, Sense};
use super::event::{AttackEvent, CallEvent, Event, EventData, MoveEvent, UID};
use super::knowledge::Knowledge;
use super::mapgen::mapgen_with_size as mapgen;
use super::time::{Timedelta, Timestamp};
use super::ui::UI;

//////////////////////////////////////////////////////////////////////////////

// Constants:

pub const MOVE_TIMER: i32 = 480;
pub const TURN_TIMER: i32 = 120;
pub const WORLD_SIZE: i32 = 100;

const LIGHT: Light = Light::Sun(Delta(2, 0));
const WEATHER: Weather = Weather::None;
const NUM_PREDATORS: i32 = 4;
const NUM_PREY: i32 = 20;

const UI_FLASH: i32 = 4;
const UI_NOISE: i32 = 8;
const UI_DAMAGE_FLASH: i32 = 6;
const UI_DAMAGE_TICKS: i32 = 6;
const UI_CALLOUT_DELAY: i32 = 4;
const UI_CALLOUT_TICKS: i32 = 20;

const SLOWED_TURNS: f64 = 1.5;

// Sight and sound distances:

pub const FOV_RADIUS_NPC: Bound = Bound::new(12);
pub const FOV_RADIUS_PC_: Bound = Bound::new(21);

const FOV_IN_TALL_GRASS: usize = 4;
const VISIBILITY_LOSS: i32 = VISIBILITY_LOSSES[FOV_IN_TALL_GRASS - 1];

pub const ATTACK_VOLUME: Bound = Bound::new(12);
pub const CALL_VOLUME:   Bound = Bound::new(12);
pub const MOVE_VOLUME:   Bound = Bound::new(8);
pub const SNEAK_VOLUME:  Bound = Bound::new(1);
pub const SNIFF_VOLUME:  Bound = Bound::new(8);

pub const FOLLOW_RANGE:  Bound = Bound::new(8);
pub const SUMMON_RANGE:  Bound = Bound::new(12);

// Miscellaneous types:

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Input { Escape, BackTab, Char(char), Click(Point) }

pub enum Light { None, Sun(Delta) }

enum Weather { None, Rain(Delta, usize) }

trait MemoryUpdate = FnOnce(&mut Knowledge, &Actor, &Board);

//////////////////////////////////////////////////////////////////////////////

// Item:

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Item { Berry, Corpse }

impl Item {
    pub fn glyph(&self) -> Glyph {
        match self {
            Item::Berry  => Glyph::wdfg('o', 0xc08000),
            Item::Corpse => Glyph::wdfg('%', 0xffffff),
        }
    }
}

//////////////////////////////////////////////////////////////////////////////

// Tile:

flags! {
    pub TileFlags(u32) {
        // Movement:
        CanWalkOn,
        CanSwimOn,
        CanFlyOver,

        // Vision:
        BlocksVision,
        LimitsVision,

        // Resources:
        DropsBerries,
        CanDrink,
        CanEat,

        // Fire:
        Flammable,
        OnFire,

        /// Deriving:
        BasicTree = BlocksVision | Flammable,
        BerryTree = LimitsVision | DropsBerries | Flammable,
        FreshWater = CanSwimOn | CanFlyOver | CanDrink,
        TallGrass = CanWalkOn | CanFlyOver | LimitsVision | Flammable,
        Free = CanWalkOn | CanFlyOver,

        AllMoves = CanWalkOn | CanSwimOn | CanFlyOver,
        ItemMoves = CanWalkOn,
        SummonMoves = CanFlyOver,
    }
}

pub type TF = TileFlags;

pub struct Tile {
    pub afire: Option<char>,
    pub flags: TileFlags,
    pub glyph: Glyph,
    pub light: Bound,
    pub description: &'static str,
}

impl Tile {
    pub fn get(ch: char) -> &'static Tile { TILES.get(&ch).unwrap() }
    pub fn try_get(ch: char) -> Option<&'static Tile> { TILES.get(&ch) }

    // Raw flags-based predicates:

    pub fn can_eat(&self) -> bool { self.flags.any(TF::CanEat) }
    pub fn can_drink(&self) -> bool { self.flags.any(TF::CanDrink) }
    pub fn drops_berries(&self) -> bool { self.flags.any(TF::DropsBerries) }
    pub fn blocks_vision(&self) -> bool { self.flags.any(TF::BlocksVision) }
    pub fn limits_vision(&self) -> bool { self.flags.any(TF::LimitsVision) }

    // Derived predicates:

    pub fn can_move_to(&self, moves: TileFlags) -> bool { self.flags.any(moves) }

    pub fn casts_shadow(&self) -> bool { self.blocks_vision() }

    pub fn is_cover(&self) -> bool { self.limits_vision() }

    pub fn opacity(&self) -> i32 {
        if self.blocks_vision() { return INITIAL_VISIBILITY; }
        if self.limits_vision() { return VISIBILITY_LOSS; }
        0
    }
}

impl Default for &'static Tile {
    fn default() -> Self { &DEFAULT_TILE }
}

impl Eq for &'static Tile {}

impl PartialEq for &'static Tile {
    fn eq(&self, other: &&'static Tile) -> bool {
        std::ptr::eq::<Tile>(*self, *other)
    }
}

static DEFAULT_TILE: LazyLock<&'static Tile> = LazyLock::new(|| TILES.get(&'#').unwrap());

static BURNOUT_TILE: LazyLock<&'static Tile> = LazyLock::new(|| TILES.get(&'A').unwrap());

static TILES: LazyLock<HashMap<char, Tile>> = LazyLock::new(|| {
    let items = [
        ('.', TF::Free,       ('.', 0xe0ffc0), "grass"),
        (',', TF::Free,       ('`', 0x60c060), "weeds"),
        ('A', TF::Free,       ('`', 0x888888), "ashes"),
        ('"', TF::TallGrass,  ('"', 0x60c000), "tall grass"),
        ('|', TF::TallGrass,  ('|', 0x60c000), "reeds"),
        ('+', TF::Free,       ('+', 0xff6060), "a flower"),
        ('~', TF::FreshWater, ('~', 0x0080ff), "water"),
        ('#', TF::BasicTree,  ('#', 0x106000), "a tree"),
        ('B', TF::BerryTree,  ('#', 0xc08000), "a berry tree"),
        ('=', TF::Free,       ('=', 0xff8000), "a bridge"),
        ('R', TF::Free,       ('.', 0xff8000), "a path"),
    ];
    let mut result = HashMap::default();
    let on_fire_flags = |x: TileFlags| {
        (x | (TF::LimitsVision | TF::OnFire)) & !(TF::BlocksVision | TF::CanWalkOn)
    };
    for (ch, flags, glyph, description) in items {
        let mut afire = None;
        if flags.any(TF::Flammable) {
            let light = Bound::new(4);
            let flags = on_fire_flags(flags);
            let glyph = Glyph::wdfg(glyph.0, 0xff0000);
            let ch = char::from_u32(ch as u32 + (0xff00 - 0x20)).unwrap();
            let description = format!("{} on fire", description).leak();
            result.insert(ch, Tile { afire: None, flags, glyph, light, description });
            afire = Some(ch);
        };
        let light = Bound::new(-1);
        let glyph = Glyph::wdfg(glyph.0, glyph.1);
        result.insert(ch, Tile { afire, flags, glyph, light, description });
    }
    result
});

//////////////////////////////////////////////////////////////////////////////

// FOV:

struct FOV {
    npc_vision: Vision,
    _pc_vision: Vision,
}

impl Default for FOV {
    fn default() -> Self {
        Self {
            npc_vision: Vision::new(FOV_RADIUS_NPC),
            _pc_vision: Vision::new(FOV_RADIUS_PC_),
        }
    }
}

impl FOV {
    fn select_vision(&mut self, me: &Actor) -> &mut Vision {
        if me.player { &mut self._pc_vision } else { &mut self.npc_vision }
    }

    fn can_see(&mut self, board: &Board, me: &Actor, point: Point) -> bool {
        let Actor { pos, dir, asleep, player, .. } = *me;
        if asleep { return pos == point; }

        let vision = self.select_vision(me);

        let dir = if player { dirs::NONE } else { dir };
        let opacity = |x| board.get_cell(x).tile.opacity();
        vision.check_point(&VisionArgs { pos, dir, opacity }, point)
    }

    fn can_see_actor(&mut self, board: &Board, me: &Actor, other: &Actor) -> bool {
        // If we can't see the cell at all, we can't see actors there.
        let point = other.pos;
        if !self.can_see(board, me, point) { return false; }

        // Actors can't hide if we're adjacent to them.
        let nearby = (point - me.pos).len_l1() <= 1;
        if nearby { return true; }

        // If they're hidden due to tall grass, then we can't see them.
        let cell = board.get_cell(point);
        if cell.tile.is_cover() && other.hidden_by_cover() { return false; }

        // If they're hidden due to being in shadow, we can't see them.
        let unlit = matches!(board.get_light(), Light::None);
        let shade = unlit || cell.shadow > 0;
        !shade || board.is_cell_lit(point)
    }

    fn compute(&mut self, board: &Board, me: &Actor) -> &Vision {
        let vision = self.select_vision(me);
        let Actor { pos, dir, asleep, player, .. } = *me;
        if asleep {
            vision.clear();
        } else {
            let dir = if player { dirs::NONE } else { dir };
            let opacity = |x| board.get_cell(x).tile.opacity();
            vision.compute(&VisionArgs { pos, dir, opacity });
        }
        vision
    }
}

//////////////////////////////////////////////////////////////////////////////

// Board:

#[derive(Clone, Default)]
pub struct Cell {
    pub eid: Option<EID>,
    pub items: ThinVec<Item>,
    pub shadow: i32,
    pub tile: &'static Tile,
}

pub struct Board {
    map: Matrix<Cell>,
    active_actor: Option<EID>,
    pub actors: ActorMap,
    pub time: Timestamp,

    // Animation:
    _effect: Effect,
    _frame_mask: Vec<bool>,

    // Lighting:
    _light: Light,
    _lighting: Lighting,
    _shadow: Vec<Delta>,
    _fires: BTreeSet<Point>,
}

impl Board {
    fn new(size: Point, light: Light) -> Self {
        let _light = light;
        let _fires = Default::default();
        let _lighting = Lighting::new(size);
        let _shadow = match _light {
            Light::Sun(x) => DeltaLOS(x).into_iter().skip(1).collect(),
            Light::None => vec![],
        };

        let cell = Cell::default();
        let time = Timedelta::from_seconds(365.75 * 86400.);

        let mut result = Self {
            map: Matrix::new(size, cell),
            active_actor: None,
            actors: Default::default(),
            time: Timestamp::default().latch(time),

            // Animation:
            _effect: Effect::default(),
            _frame_mask: vec![],

            // Lighting:
            _light,
            _lighting,
            _shadow,
            _fires,
        };
        result.reset(Tile::get('.'));
        result
    }

    // Animation:

    fn add_effect(&mut self, effect: Effect) {
        self._effect = std::mem::take(&mut self._effect).and(effect);
        self._frame_mask.clear();
    }

    fn has_callback(&self) -> bool {
        let Some(event) = self._effect.events.first() else { return false };
        event.frame() <= 0 || self._effect.frames.is_empty()
    }

    fn pop_callback(&mut self, rng: &mut RNG) -> Option<CB> {
        assert!(self.has_callback());
        match self._effect.events.remove(0) {
            effect::Event::Other { point, what: FT::Fire, .. } => {
                self.start_fire(point, 0.75, rng);
                None
            },
            effect::Event::Callback { callback, .. } => Some(callback),
            effect::Event::Other { .. } => None,
        }
    }

    fn pop_frame(&mut self) -> Option<Frame> {
        if self._effect.frames.is_empty() { return None; }

        let result = self._effect.frames.remove(0);
        for x in &mut self._effect.events { x.update_frame(|x| x - 1); }
        self._frame_mask.clear();
        Some(result)
    }

    fn pov_sees_effect(&mut self, pov: EID, fov: &mut FOV) -> bool {
        let Some(frame) = self.get_frame() else { return false };
        let Some(me) = self.actors.get(pov) else { return false };
        let count = frame.len();

        if self._frame_mask.is_empty() {
            self._frame_mask = self._compute_frame_mask(me, frame, fov);
        }
        assert!(self._frame_mask.len() == count);

        // Cheap check: are any of the particles directly visible?
        if self._frame_mask.iter().any(|&x| x) { return true; }

        // Expensive check: does lighting for any visible cell change?
        let seen = fov.select_vision(me).get_points_seen();
        let prev: Vec<_> = seen.iter().map(|&x| self.is_cell_lit(x)).collect();
        self.redo_effect_updates();
        let next: Vec<_> = seen.iter().map(|&x| self.is_cell_lit(x)).collect();
        self.undo_effect_updates();

        prev != next
    }

    fn redo_effect_updates(&mut self) {
        self._enter_effect_frame(true);
    }

    fn undo_effect_updates(&mut self) {
        self._enter_effect_frame(false);
    }

    fn _compute_frame_mask(&self, me: &Actor, frame: &Frame, fov: &mut FOV) -> Vec<bool> {
        assert!(self._frame_mask.is_empty());

        let vision = fov.select_vision(me);
        let visible = |x| vision.can_see(x);

        frame.iter().map(|x| match &x.data {
            ParticleData::Light(..) => false,
            ParticleData::Shift(..) | ParticleData::Sight(..) => visible(x.point),
            ParticleData::Sound(range, ..) => visible(x.point) || range.contains(x.point - me.pos),
        }).collect()
    }

    fn _enter_effect_frame(&mut self, active: bool) {
        let Some(mut frame) = self.get_frame().cloned() else { return };

        if !active { frame.reverse(); }

        frame.iter().for_each(|x| match &x.data {
            &ParticleData::Light(light) => {
                let prev = self._compute_light(x.point);
                let next = std::cmp::max(prev, light.radius);
                if prev == next { return; }

                let radius = if active { next } else { prev };
                self._lighting.set_light(x.point, radius);
            },
            &ParticleData::Shift(mut source) => {
                let mut target = x.point;
                if source == target { return; }

                if !active { swap(&mut source, &mut target); }

                let None = self.get_cell(target).eid else { return };
                let Some(eid) = self.get_cell(source).eid else { return };

                self.move_actor(eid, target);
            },
            ParticleData::Sight(..) => {},
            ParticleData::Sound(..) => {},
        });
    }

    // Getters:

    pub fn animation_running(&self) -> bool { self.get_frame().is_some() }

    pub fn get_cell(&self, p: Point) -> &Cell { self.map.entry_ref(p) }

    pub fn get_actor(&self, eid: EID) -> Option<&Actor> { self.actors.get(eid) }

    pub fn get_frame(&self) -> Option<&Frame> { self._effect.frames.first() }

    pub fn get_light(&self) -> &Light { &self._light }

    pub fn get_size(&self) -> Point { self.map.size() }

    pub fn get_status(&self, p: Point, moves: TileFlags) -> Status {
        let Cell { eid, tile, .. } = self.get_cell(p);
        if !tile.can_move_to(moves)  { return Status::Blocked; }
        if eid.is_some() { Status::Occupied } else { Status::Free }
    }

    pub fn get_tile(&self, p: Point) -> &'static Tile { self.get_cell(p).tile }

    pub fn is_cell_lit(&self, p: Point) -> bool { self._lighting.get_light(p) > 0 }

    // Item setters:

    fn add_item(&mut self, eid: Option<EID>, pos: Point, item: Item) {
        let Some(cell) = self.map.entry_mut(pos) else { return };
        if !cell.tile.can_move_to(TileFlags::ItemMoves) { return };

        cell.items.push(item);

        let Some(eid) = eid else { return };
        let Some(actor) = self.actors.get_mut(eid) else { return };

        actor.known.update_items(pos, &item);
        actor.ai.observe_item_drop(pos, &item);
    }

    fn remove_item(&mut self, pos: Point, item: Item) -> bool {
        let Some(c) = self.map.entry_mut(pos) else { return false };
        let Some(i) = c.items.iter().position(|&x| x == item) else { return false };

        c.items.remove(i);
        true
    }

    // Actor setters:

    fn add_actor(&mut self, args: &ActorArgs, env: &mut Env) {
        let ActorArgs { eid, pos, .. } = *args;
        let cell = self.map.entry_mut(pos).unwrap();
        let prev = cell.eid.replace(eid);
        assert!(prev.is_none());

        self.actors.add(args, &mut env.rng);
        self._update_light(pos);

        let actor = &mut self.actors[eid];
        actor.asleep = true;
        self.observe_visible_cells(eid, env);

        let actor = &mut self.actors[eid];
        actor.asleep = false;
        actor.known.mark_turn_boundary(actor.speed, self.time);
    }

    fn move_actor(&mut self, eid: EID, target: Point) {
        let actor = &mut self.actors[eid];
        let source = replace(&mut actor.pos, target);

        let old = self.map.entry_mut(source).unwrap().eid.take();
        let new = replace(&mut self.map.entry_mut(target).unwrap().eid, old);
        assert!(old == Some(eid));
        assert!(new.is_none());

        self._update_light(source);
        self._update_light(target);
    }

    fn swap_actors(&mut self, source: Point, target: Point) {
        assert!(source != target);

        let old = self.map.entry_mut(source).unwrap().eid.unwrap();
        let new = self.map.entry_mut(target).unwrap().eid.unwrap();

        self.actors[old].pos = target;
        self.actors[new].pos = source;

        self.map.entry_mut(source).unwrap().eid = Some(new);
        self.map.entry_mut(target).unwrap().eid = Some(old);

        self._update_light(source);
        self._update_light(target);
    }

    fn remove_actor(&mut self, eid: EID) {
        // The player is not removed, since we render from its POV.
        let actor = &mut self.actors[eid];
        let &mut Actor { pos, player, leader, .. } = actor;
        let team: Vec<_> = actor.team.iter().filter_map(
            |x| if let &Teammate::Out(oid) = x { Some(oid) } else { None }).collect();
        let ind = actor.to_individual();
        if player { return; }

        // Remove the actor from the spatial map.
        let existing = self.map.entry_mut(pos).unwrap().eid.take();
        assert!(existing == Some(eid));

        // Remove the actor from the ActorMap.
        let okay = self.actors.remove(eid).is_some();
        assert!(okay);

        // Remove the actor's light source.
        self._update_light(pos);

        // Mark the actor as inactive, if it was active.
        if self.active_actor == Some(eid) { self.active_actor = None; }

        // Delete edges between this actor and its teammates.
        if let Some(x) = leader {
            let leader = &mut self.actors[x];
            for edge in &mut leader.team {
                if !matches!(edge, Teammate::Out(x) if *x == eid) { continue; }
                *edge = Teammate::In(ind);
                break;
            }
            leader.summons.retain(|&x| x != eid);
        }
        for x in team { self.actors[x].leader = None; }
    }

    // Tile setters:

    fn reset(&mut self, tile: &'static Tile) {
        self.map.fill(Cell { tile, ..Default::default() });
        self._update_edge_shadows();
        self.active_actor = None;
        self.actors.clear();
    }

    fn set_tile(&mut self, point: Point, tile: &'static Tile) {
        let Some(cell) = self.map.entry_mut(point) else { return; };

        if !tile.can_move_to(TileFlags::ItemMoves) { cell.items.clear(); }

        let old_shadow = if cell.tile.casts_shadow() { 1 } else { 0 };
        let new_shadow = if tile.casts_shadow() { 1 } else { 0 };

        cell.tile = tile;

        self._update_light(point);
        self._update_shadow(point, new_shadow - old_shadow);
        self._lighting.set_opacity(point, tile.opacity());

        let x = &mut self._fires;
        if tile.flags.any(TF::OnFire) { x.insert(point); } else { x.remove(&point); };
    }

    fn start_fire(&mut self, point: Point, p: f64, rng: &mut RNG) {
        let Some(cell) = self.map.entry_mut(point) else { return };
        let Some(tile) = cell.tile.afire else { return };
        if rng.random_bool(p) { self.set_tile(point, Tile::get(tile)) }
    }

    fn step_fires(&mut self, rng: &mut RNG) {
        let spread = 0.125;
        let burnout = 1.0 * spread;
        let fires: Vec<_> = self._fires.iter().cloned().collect();
        for &pos in &fires {
            for &dir in &dirs::ALL { self.start_fire(pos + dir, spread, rng); }
            if rng.random_bool(burnout) { self.set_tile(pos, &*BURNOUT_TILE); }
        }
    }

    // Knowledge:

    fn observe_event(&mut self, eid: EID, senses: &Senses, source: &mut Source) {
        source.event.reset();
        if source.eid == Some(eid) { return; }
        let Some(actor) = self.actors.get(eid) else { return };

        let (heard, seen) = (senses.heard(), senses.seen() && !actor.player);
        if !heard && !seen { return; }

        let Source { eid: oid, event } = source;
        event.sense = if seen { Sense::Sight } else { Sense::Sound };

        self._update_memory(eid, |known, me, _| known.observe_event(me, *oid, event));
    }

    fn observe_knockout(&mut self, eid: EID, oid: EID, event: &mut Event) {
        event.reset();
        if eid == oid { return; }
        self._update_memory(eid, |known, me, _| known.observe_knockout(me, oid, event));
    }

    fn observe_visible_cells(&mut self, eid: EID, env: &mut Env) {
        self._update_memory(eid, |known, me, board| {
            let vision = env.fov.compute(board, me);
            known.update(me, board, vision, &mut env.rng);
        });
    }

    fn _update_memory(&mut self, eid: EID, cb: impl MemoryUpdate) {
        let Some(actor) = self.actors.get_mut(eid) else { return };

        // SAFETY: Non-local! Knowledge updates don't access actors' AIState
        // or their Knowledge. AIState updates don't access AIState.
        let ai = unsafe { &mut *(actor.ai.as_mut() as *mut AIState) };
        let known = unsafe { &mut *(actor.known.as_mut() as *mut Knowledge) };

        let actor = &self.actors[eid];
        cb(known, actor, self);

        let events = std::mem::take(&mut known.events);
        for event in &events { ai.observe_event(actor, event); }
    }

    // Lighting:

    fn _compute_light(&self, point: Point) -> i32 {
        let cell = self.get_cell(point);
        let light = cell.tile.light.radius;
        let actor = cell.eid.map(|x| self.actors[x].species.light.radius).unwrap_or(-1);
        std::cmp::max(actor, light)
    }

    fn _update_light(&mut self, point: Point) {
        let light = self._compute_light(point);
        self._lighting.set_light(point, light);
    }

    fn _update_shadow(&mut self, point: Point, delta: i32) {
        if delta == 0 { return; }
        for &x in &self._shadow {
            let Some(cell) = self.map.entry_mut(point + x) else { continue; };
            cell.shadow += delta;
            assert!(cell.shadow >= 0);
        }
    }

    fn _update_edge_shadows(&mut self) {
        let delta = if self.map.default().tile.casts_shadow() { 1 } else { 0 };
        if delta == 0 || self._shadow.is_empty() { return; }

        let Point(sx, sy) = self.map.size();
        for x in -1..=sx {
            self._update_shadow(Point(x, -1), delta);
            self._update_shadow(Point(x, sy), delta);
        }
        for y in 0..sy {
            self._update_shadow(Point(-1, y), delta);
            self._update_shadow(Point(sx, y), delta);
        }
    }
}

//////////////////////////////////////////////////////////////////////////////

// Event delivery:

type SenseMap = HashMap<EID, Senses>;

const SENSE_SEEN: u8 = 1 << 0;
const SENSE_HEARD: u8 = 1 << 1;

#[derive(Clone, Copy, Default)]
struct Senses(u8);

impl Senses {
    fn seen(&self) -> bool { self.0 & SENSE_SEEN != 0 }
    fn heard(&self) -> bool { self.0 & SENSE_HEARD != 0 }
}

impl std::ops::BitOr for Senses {
    type Output = Senses;
    fn bitor(self, other: Self) -> Self::Output {
        Self(self.0 | other.0)
    }
}

struct Source {
    eid: Option<EID>,
    event: Event,
}

struct Sighting {
    eid: EID,
    merged: Senses,
    source: Senses,
    target: Senses,
}

struct Noise {
    cause: Option<EID>,
    check: Option<EID>,
    point: Point,
    volume: Bound,
}

impl Noise {
    fn from_eid(eid: EID, point: Point, volume: Bound) -> Self {
        Self { cause: Some(eid), check: Some(eid), point, volume }
    }

    fn from_actor(me: &Actor, volume: Bound) -> Self {
        Self::from_eid(me.eid, me.pos, volume)
    }

    fn for_target(me: &Actor, point: Point, volume: Bound, target: Option<EID>) -> Self {
        Self { cause: Some(me.eid), check: target, point, volume }
    }
}

fn create_event(board: &Board, eid: EID, point: Point, data: EventData) -> Source {
    create_guess(board, Some(eid), point, data)
}

fn create_guess(board: &Board, eid: Option<EID>, point: Point, data: EventData) -> Source {
    let loc = Location { pos: point, time: board.time };
    let event = Event { uid: None, old: None, loc, data, sense: Sense::Sight };
    Source { eid, event }
}

fn detect_noise(board: &Board, noise: &Noise, fov: &mut FOV) -> SenseMap {
    let Noise { cause, check, point, volume } = *noise;
    let mut result = SenseMap::default();

    let other = check.and_then(|x| board.actors.get(x));

    for (eid, me) in &board.actors {
        if cause == Some(eid) { continue; }
        if me.asleep && volume.radius == 1 && point != me.pos { continue; }

        let seen = if let Some(other) = other {
            fov.can_see_actor(board, me, other)
        } else {
            fov.can_see(board, me, point)
        };
        let heard = volume.contains(point - me.pos);
        if !seen && !heard { continue; }

        let seen = if seen { SENSE_SEEN } else { 0 };
        let heard = if heard { SENSE_HEARD } else { 0 };
        result.insert(eid, Senses(seen | heard));
    }
    result
}

fn merge_views(board: &Board, saw_source: &SenseMap, saw_target: &SenseMap) -> Vec<Sighting> {
    let mut result = vec![];

    for (eid, _) in &board.actors {
        let source = saw_source.get(&eid).copied();
        let target = saw_target.get(&eid).copied();
        if source.is_none() && target.is_none() { continue; }

        let source = source.unwrap_or_default();
        let target = target.unwrap_or_default();
        result.push(Sighting { eid, merged: source | target, source, target })
    }
    result
}

fn get_sightings(board: &Board, noise: &Noise, fov: &mut FOV) -> Vec<Sighting> {
    let seen = detect_noise(board, noise, fov);
    merge_views(board, &seen, &Default::default())
}

//////////////////////////////////////////////////////////////////////////////

// Action helpers:

fn apply_update(state: &mut State, eid: EID, update: Update) {
    use Update::*;
    let me = &mut state.board.actors[eid];
    match update {
        CommandFailure if me.leader == Some(state.player) => {
            let message = format!("{} gave up on your command.", me.upper());
            state.env.ui.log.log_failure(message);
            me.command = None;
        }
        CommandFailure | CommandSuccess => me.command = None,
    }
}

fn can_attack(board: &Board, me: &Actor, target: Point, range: Range) -> bool {
    let moves = range.moves;
    let (known, source) = (&*me.known, me.pos);

    if source == target { return false; }
    if !known.get(target).visible() { return false; }
    if !range.bound.contains(source - target) { return false; }

    let los = LOS(source, target);
    los[1..los.len() - 1].iter().all(|&p| {
        matches!(known.get(p).status_for(moves), Status::Free) &&
        matches!(board.get_status(p, moves), Status::Free)
    })
}

fn can_summon(board: &Board, me: &Actor, target: Point) -> bool {
    if !me.known.get(target).can_see_actor_at() { return false; }

    let range = Range { bound: SUMMON_RANGE, moves: TileFlags::SummonMoves };
    can_attack(board, me, target, range)
}

fn hit_tile(state: &mut State, eid: EID, target: Point) {
    let State { board, env, .. } = state;
    if !board.get_tile(target).drops_berries() { return; }

    let rng = &mut env.rng;
    let n = *weighted(&[(1, 0), (2, 1), (1, 2)], rng);
    for _ in 0..n {
        let pos = target + *sample(&dirs::ALL, rng);
        board.add_item(Some(eid), pos, Item::Berry);
    }
}

fn hit_actor(state: &mut State, eid: EID, tid: EID, attack: &Attack, logged: bool) {
    let State { board, env, .. } = state;
    let Some(target) = board.actors.get_mut(tid) else { return; };

    let (pos, lower, upper) = (target.pos, target.lower(), target.upper());

    let species = target.species;
    let critted = env.rng.random_range(0..16) == 0;
    let factor = if critted { 1.5 } else { 1. } * env.rng.random_range(0.85..=1.);
    let damage = (factor * attack.damage as f64).round() as i32;
    let damage = if species.human() { 1 } else { damage };

    target.cur_hp = std::cmp::max(target.cur_hp - damage, 0);
    let fainted = target.cur_hp == 0;

    let noise = Noise::from_actor(target, ATTACK_VOLUME);
    let sightings = get_sightings(board, &noise, &mut env.fov);

    // Create a knockout event to deliver to entities.
    let data = EventData::Forget;
    let event = &mut create_event(board, tid, pos, data).event;

    // Deliver the knockout event to everyone that saw or heard the attack.
    for s in &sightings {
        if fainted { board.observe_knockout(s.eid, tid, event); }
        if s.eid != state.player || !s.source.seen() { continue; }

        let log = &mut env.ui.log;
        if !logged { log.log(format!("Something attacked {}!", lower)); }
        if critted { log.log_append("A critical hit!"); }
        if fainted { log.log_append(format!("{} fainted!", upper)); }
    }

    // If the player is the target, they won't be in `sightings`; log here.
    if tid == state.player {
        let log = &mut env.ui.log;
        if !logged { log.log(format!("Something attacked {}!", lower)); }
        if critted { log.log_append("A critical hit!"); }
        if fainted { log.log_append("You die..."); }
    }

    if fainted {
        board.remove_actor(tid);
        board.add_item(Some(eid), pos, Item::Corpse);
        state.record_remove(tid, pos, species);
    }
}

fn shout(state: &mut State, eid: EID, message: &str, command: Option<(EID, &Command)>) {
    let board = &mut state.board;
    let Actor { pos: source, player, species, .. } = board.actors[eid];
    let noise = Noise::from_eid(eid, source, CALL_VOLUME);
    let sightings = get_sightings(board, &noise, &mut state.env.fov);

    // Create a call event that carries species info.
    let data = EventData::Call(CallEvent { call: Call::Command, species });
    let event = &mut create_event(board, eid, source, data);

    // For attack commands, also create a threat ping for the target.
    let mut threat = match command {
        Some((_, Command::Attack(_, AttackTarget { uid: Some(uid), loc }))) => {
            let eid = board.actors[eid].known.trace(*uid).and_then(|x| x.eid());
            Some(&mut create_guess(board, eid, loc.pos, EventData::Threat))
        }
        _ => None,
    };
    let mut delivered = false;

    // Deliver the CallEvent to each other actor that heard the shout.
    for s in &sightings {
        board.observe_event(s.eid, &s.merged, event);

        // For attack commands, deliver a threat ping and target its UID.
        if event.event.uid.is_some() && let Some((oid, command)) = command && s.eid == oid {
            let mut command = command.clone();
            if let Command::Attack(_, target) = &mut command {
                target.uid = threat.as_mut().and_then(
                    |x| { board.observe_event(oid, &Senses(SENSE_HEARD), x); x.event.uid });
            }
            board.actors[oid].command = Some(command);
            delivered = true;
        }

        if s.eid != state.player { continue; }

        let log = &mut state.env.ui.log;
        let actor = &board.actors[eid];
        let source = if s.merged.seen() { actor.upper() } else { "Someone".into() };
        log.log_notable(format!("{} shouts: \"{}\"", source, message));
    }

    // The player won't get an event when they shout. Log here instead.
    let log = &mut state.env.ui.log;
    if player && command.is_some() && !delivered {
        log.log_failure(format!("You shout: \"{}\", but they do not hear.", message));
    } else if player {
        log.log_success(format!("You shout: \"{}\"", message));
    }
}

fn summon_actor(state: &mut State, eid: EID, target: Point, index: usize, team: usize) {
    let State { board, env, .. } = state;
    let teammate = board.actors[eid].team.get(team);
    let Some(Teammate::In(teammate)) = teammate else { return };

    let name = teammate.name.as_ref().map(Rc::clone);
    let Individual { eid: oid, species, cur_hp, max_hp, .. } = *teammate;
    let (leader, player) = (Some(eid), false);
    let args = ActorArgs { eid: oid, name, player, leader, species, pos: target };
    board.add_actor(&args, env);

    let other = &mut board.actors[oid];
    other.cur_hp = cur_hp;
    other.max_hp = max_hp;

    let me = &mut board.actors[eid];
    let index = std::cmp::min(index, me.summons.len());
    me.team[team] = Teammate::Out(oid);
    me.summons.insert(index, oid);
}

fn try_recall(state: &mut State, eid: EID, oid: EID, quiet: bool) -> bool {
    let leader = &state.board.actors[eid];
    let summon = &state.board.actors[oid];
    if summon.leader != Some(eid) { return false; }

    let (source, target) = (leader.pos, summon.pos);
    if !can_summon(&state.board, leader, target) { return false; }

    if leader.player && !quiet {
        state.env.ui.log.log_neutral(format!("You withdraw {}.", summon.lower()));
        state.env.ui.log.end_menu_logging();
    }

    let cb: CB = Box::new(move |x| x.board.remove_actor(oid));
    let effect = effect::RecallEffect(source, target);
    state.add_effect(apply_effect(effect, FT::Recall, cb));
    true
}

fn try_switch(state: &mut State, eid: EID, oid: EID, team: usize, quiet: bool) -> bool {
    let leader = &state.board.actors[eid];
    let summon = &state.board.actors[oid];
    if summon.leader != Some(eid) { return false; }

    let (source, target) = (leader.pos, summon.pos);
    if !can_summon(&state.board, leader, target) { return false; }

    let index = leader.summons.iter().position(|&x| x == oid);
    let Some(index) = index else { return false };

    let teammate = leader.team.get(team);
    let Some(Teammate::In(ind)) = teammate else { return false };

    let Individual { species, cur_hp, .. } = *ind;
    if cur_hp == 0 { return false; }

    let tile = state.board.get_tile(target);
    if !tile.can_move_to(species.moves) { return false; }

    if !quiet {
        let (old, new) = (summon.upper(), ind.desc());
        shout(state, eid, &format!("{}, return! Go, {}!", old, new), None);
    }

    let recall: CB = Box::new(move |x| x.board.remove_actor(oid));
    let summon: CB = Box::new(move |x| summon_actor(x, eid, target, index, team));
    let effect = effect::SwitchEffect(source, target);
    let effect = apply_effect(effect, FT::Recall, recall);
    let effect = apply_effect(effect, FT::Summon, summon);
    state.add_effect(effect);
    true
}

//////////////////////////////////////////////////////////////////////////////

// Turn-taking:

pub fn move_ready(me: &Actor) -> bool { me.move_timer <= 0 }

pub fn turn_ready(me: &Actor) -> bool { me.turn_timer <= 0 }

fn drain(me: &mut Actor, result: &ActionResult) {
    me.move_timer += (MOVE_TIMER as f64 * result.moves).round() as i32;
    me.turn_timer += (TURN_TIMER as f64 * result.turns).round() as i32;
}

fn advance_turn(board: &mut Board, rng: &mut RNG) -> Option<EID> {
    if let Some(x) = board.active_actor { return Some(x); }

    let mut best = None;
    for (eid, actor) in &board.actors {
        assert!(actor.speed > 0.);
        let left = (actor.turn_timer as f64) * (1. / TURN_TIMER as f64);
        let wait = Timedelta::from_seconds(left / actor.speed);
        if let Some((_, x)) = best && wait >= x { continue; }
        best = Some((eid, wait));
    }

    let (eid, wait) = best?;
    let time = board.time.latch(wait);
    let wait = std::cmp::max(wait, Timedelta::default());
    let charge = wait.seconds() * TURN_TIMER as f64;

    let next = time.floor();
    let prev = board.time.floor();
    for _ in prev..next { board.step_fires(rng); }

    for (_, actor) in &mut board.actors {
        let delta = (charge * actor.speed).round() as i32;
        if actor.move_timer > 0 { actor.move_timer -= delta; }
        if actor.turn_timer > 0 { actor.turn_timer -= delta; }

        if actor.eid != eid { continue; }
        actor.known.cleanup_old_events(actor.player);
    }

    board.active_actor = Some(eid);
    board.time = time;
    Some(eid)
}

//////////////////////////////////////////////////////////////////////////////

// Action:

#[derive(Debug)]
pub enum Action {
    Idle,
    Rest,
    WaitForInput,
    SniffAround,
    Look { look: Delta },
    Drink { dir: Delta },
    Eat { dir: Delta, item: Option<Item> },
    Call { look: Delta, call: Call },
    Help { look: Delta, dir: Delta, uid: UID },
    Move { look: Delta, step: Delta, turns: f64 },
    Attack { target: Point, attack: &'static Attack },
    Recall { summon: usize },
    Summon { team: usize, dir: Delta },
    Switch { summon: usize, team: usize, quiet: bool, fallback: bool },
    Shout { summon: usize, command: Command },
}

struct ActionResult {
    success: bool,
    moves: f64,
    turns: f64,
}

impl ActionResult {
    fn failure() -> Self { Self { success: false, moves: 0., turns: 1. } }
    fn success() -> Self { Self::success_turns(1.) }
    fn success_moves(moves: f64) -> Self { Self { success: true,  moves, turns: 1. } }
    fn success_turns(turns: f64) -> Self { Self { success: true,  moves: 0., turns } }
}

fn decide_action(state: &mut State, eid: EID, leader: Option<EID>) -> Action {
    let env = &mut state.env;
    state.board.observe_visible_cells(eid, env);
    if let Some(x) = leader { state.board.observe_visible_cells(x, env); }

    if eid == state.player {
        let result = replace(&mut state.input, Action::WaitForInput);
        state.record_action(&result, eid);
        return result;
    }

    let State { board, env, .. } = state;
    let debug = state.debug.as_deref_mut();

    // SAFETY: Non-local! AIState updates don't access the Actor's AIState.
    let actor = &mut board.actors[eid];
    let ai = unsafe { &mut *(actor.ai.as_mut() as *mut AIState) };

    let actor = &board.actors[eid];
    let leader = leader.map(|x| &board.actors[x]);

    let rng = &mut env.rng;
    let fov = env.fov.select_vision(actor);
    let plan = ai.plan(actor, AIEnv { leader, debug, fov, rng });

    state.record_action(&plan.action, eid);

    plan.update.into_iter().for_each(|x| apply_update(state, eid, x));

    plan.action
}

fn commit_action(state: &mut State, eid: EID, action: Action) -> ActionResult {
    let me = &mut state.board.actors[eid];
    me.asleep = matches!(action, Action::Rest);
    let source = me.pos;

    match action {
        Action::Idle => ActionResult::success(),
        Action::Rest => ActionResult::success(),
        Action::WaitForInput => ActionResult::failure(),
        Action::SniffAround => {
            let noise = Noise::from_actor(me, SNIFF_VOLUME);
            let board = &mut state.board;
            let sightings = get_sightings(board, &noise, &mut state.env.fov);

            // Create a sniff event, because hunting makes noise.
            let data = EventData::Sniff;
            let event = &mut create_event(board, eid, source, data);

            // Deliver the sniff event to any actor that saw or heard it.
            for s in &sightings {
                board.observe_event(s.eid, &s.merged, event);
                if s.eid != state.player { continue; }

                let seen = s.source.seen();
                let join = if seen { " is" } else { "" };
                let desc = if seen { &board.actors[eid].upper() } else { "You hear something" };
                state.env.ui.log.log(format!("{}{} tracking a scent...", desc, join));
            }

            let effect = apply_noise(source, 0xffff00, "*sniff*", noise.volume);
            state.add_effect(effect);
            ActionResult::success()
        }
        Action::Look { look } => {
            me.face_direction(look);
            ActionResult::success()
        }
        Action::Drink { dir } => {
            let target = source + dir;
            if dir.len_l1() > 1 { return ActionResult::failure(); }

            me.face_direction(dir);
            let okay = state.board.get_cell(target).tile.can_drink();
            if !okay { return ActionResult::failure(); }

            let color = 0x0080ff;
            state.add_effect(apply_flash(source, target, color, None));
            ActionResult::success()
        }
        Action::Eat { dir, item } => {
            let target = source + dir;
            if dir.len_l1() > 1 { return ActionResult::failure(); }

            me.face_direction(dir);
            let cell = state.board.get_cell(target);
            let okay = match item {
                Some(x) => cell.items.iter().find(|&&y| y == x).is_some(),
                None => cell.tile.can_eat(),
            };
            if !okay { return ActionResult::failure(); }

            let color = if item == Some(Item::Corpse) { 0xff0000 } else { 0xffff00 };
            let cb: CB = Box::new(move |state| {
                let Some(item) = item else { return };
                state.board.remove_item(target, item);
            });
            state.add_effect(apply_flash(source, target, color, Some(cb)));
            ActionResult::success()
        }
        Action::Call { look, .. } | Action::Help { look, .. } => {
            let species = me.species;
            let noise = Noise::from_actor(me, CALL_VOLUME);
            let board = &mut state.board;
            let sightings = get_sightings(board, &noise, &mut state.env.fov);

            // The callout text depends on the call type.
            let color = 0xff8000;
            let call = if let Action::Call { call, .. } = action { call } else { Call::Help };
            let (text, prefix, suffix, wait) = match call {
                Call::Help    => ("*chirp*", "call", " for help!", true),
                Call::Command => ("*shout*", "shout", " a command!", false),
                Call::Warning => ("*grr*", "growl", "...", false),
            };

            // Create a call event, and, for calls-for-help, a threat ping.
            let mut threat = match action {
                Action::Help { dir, uid, .. } => {
                    let pos = dir + source;
                    let eid = board.actors[eid].known.trace(uid).and_then(|x| x.eid());
                    Some(&mut create_guess(board, eid, pos, EventData::Threat))
                }
                _ => None,
            };
            let data = EventData::Call(CallEvent { call, species });
            let event = &mut create_event(board, eid, source, data);

            // Deliver the call event to any actor that heard it.
            //
            // If it was a call-for-help, and if that actor accepted the call,
            // then additionally deliver the threat location ping.
            for s in &sightings {
                board.observe_event(s.eid, &s.merged, event);

                if let Some(threat) = &mut threat && event.event.uid.is_some() &&
                   board.actors.get(s.eid).map_or(false, |x| x.ai.accepted_call()) {
                    board.observe_event(s.eid, &Senses(SENSE_HEARD), threat);
                }

                if s.eid != state.player { continue; }

                let seen = s.source.seen();
                let join = if seen { "ed" } else { "" };
                let desc = if seen { &board.actors[eid].upper() } else { "You hear something" };
                state.env.ui.log.log(format!("{} {}{}{}", desc, prefix, join, suffix));
            }

            // For some call types, we look before calling; when calling for
            // help, we shout in the direction of our allies, then look.
            let cb = move |state: &mut State| {
                let Some(me) = state.board.actors.get_mut(eid) else { return };
                me.face_direction(look);
            };
            let mut effect = apply_noise(source, color, text, CALL_VOLUME);
            if wait {
                effect.sub_on_finished(Box::new(cb));
            } else {
                cb(state);
            }
            state.add_effect(effect);
            ActionResult::success()
        }
        Action::Move { look, step, turns } => {
            if step.len_l1() > 1 { return ActionResult::failure(); }

            me.face_direction(look);
            let slow = me.leader.is_none() && !move_ready(me);
            let turns = if slow { turns.max(SLOWED_TURNS) } else { turns };
            if step == dirs::NONE { return ActionResult::success_turns(turns); }

            // Moving diagonally is slower. Moving quickly is noisier.
            let noisy = turns <= 1.;
            let moves = me.species.moves;
            let turns = step.len_l2() * turns;
            let color = me.species.glyph.fg();
            let player = me.player;
            let target = source + step;
            let allied = player || me.leader == Some(state.player);

            let (board, log) = (&mut state.board, &mut state.env.ui.log);
            let cell = board.get_cell(target);
            let swap = cell.eid.is_some();

            if !cell.tile.can_move_to(moves) {
                board.actors[eid].face_direction(step);
                return ActionResult::failure();
            }

            if let Some(x) = cell.eid && board.actors[x].leader != Some(eid) {
                board.actors[eid].face_direction(step);
                if player { log.log_failure("There's something in the way!"); }
                return ActionResult::failure();
            }

            board.time = board.time.bump();

            let volume = if noisy { MOVE_VOLUME } else { SNEAK_VOLUME };
            let noise = Noise::from_eid(eid, source, volume);
            let saw_source = detect_noise(board, &noise, &mut state.env.fov);

            if swap {
                board.swap_actors(source, target);
            } else {
                board.move_actor(eid, target);
            }

            let noise = Noise::from_eid(eid, target, volume);
            let saw_target = detect_noise(board, &noise, &mut state.env.fov);
            let sightings = merge_views(board, &saw_source, &saw_target);

            // Deliver a MoveEvent to each other actor that saw the move.
            let data = EventData::Move(MoveEvent { from: source });
            let event = &mut create_event(board, eid, target, data);
            for s in &sightings {
                state.board.observe_event(s.eid, &s.merged, event);
                if s.eid != state.player || allied { continue; }

                let color = if s.merged.seen() { color } else { Color::white() };
                state.env.ui.animate_move(color, source, 0);
                state.env.ui.animate_move(color, target, 1);
            }
            ActionResult::success_turns(turns)
        }
        Action::Attack { attack, target } => {
            let board = &mut state.board;
            let me = &board.actors[eid];
            let range = me.species.range(attack);

            if !can_attack(board, me, target, range) {
                board.actors[eid].face_direction(target - source);
                return ActionResult::failure();
            }

            board.time = board.time.bump();

            let volume = ATTACK_VOLUME;
            let noise = Noise::from_actor(me, volume);
            let saw_source = detect_noise(board, &noise, &mut state.env.fov);

            let dir = target - source;
            let tid = board.get_cell(target).eid;
            let lid = tid.and_then(|x| board.actors[x].leader.or(tid));
            let me = &mut board.actors[eid];
            me.face_direction(dir);

            let noise = Noise::for_target(me, target, volume, tid);
            let saw_target = detect_noise(board, &noise, &mut state.env.fov);
            let sightings = merge_views(board, &saw_source, &saw_target);

            // Deliver an AttackEvent to each other actor that heard the attack.
            // TODO: Maybe also deliver an event revealing the targeted actor?
            let combat = tid.is_some();
            let data = EventData::Attack(AttackEvent { combat, hostile: false });
            let event = &mut create_event(board, eid, source, data);
            let mut logged = false;
            for s in &sightings {
                let other = &state.board.actors[s.eid];
                let extra = if other.player { 0 } else { SENSE_HEARD };
                let hostile = other.leader.or(Some(s.eid)) == lid;

                event.event.data = EventData::Attack(AttackEvent { combat, hostile });
                state.board.observe_event(s.eid, &Senses(s.source.0 | extra), event);
                if s.eid != state.player { continue; }

                let actors = &state.board.actors;
                let attacker = if s.source.seen() { Some(&actors[eid]) } else { None };
                let attacked = if s.target.seen() { tid.map(|x| &actors[x]) } else { None };
                logged = true;

                let line = if let Some(a) = attacker && let Some(b) = attacked {
                    format!("{} attacked {} with {}!", a.upper(), b.lower(), attack.name)
                } else if let Some(a) = attacker {
                    format!("{} used {}!", a.upper(), attack.name)
                } else if let Some(b) = attacked {
                    format!("Something attacked {}!", b.lower())
                } else {
                    "You hear fighting nearby!".into()
                };
                state.env.ui.log.log(line);
            }

            let cb: CB = Box::new(move |state| {
                hit_tile(state, eid, target);
                let Some(tid) = tid else { return; };

                // TODO: When we animate the HP bar, execute hit_actor now
                // and only defer remove_actor to the post-damage callback.
                let cb: CB = Box::new(move |x| { hit_actor(x, eid, tid, attack, logged); });
                state.add_effect(apply_damage(target, cb));
            });

            let rng = &mut state.env.rng;
            let shift = Particle::shift(source, source);
            let effect = (attack.effect)(rng, source, target);
            let effect = Effect::constant(shift, effect.frames.len() as i32).and(effect);
            state.add_effect(apply_effect(effect, FT::Hit, cb));
            ActionResult::success_moves(1.)
        }
        Action::Recall { summon } => {
            let summon = me.summons.get(summon);
            let Some(&oid) = summon else { return ActionResult::failure() };
            if !try_recall(state, eid, oid, /*quiet=*/true) { return ActionResult::failure(); }
            ActionResult::success()
        }
        Action::Switch { summon, team, quiet, fallback } => {
            let player = me.player;
            let summon = me.summons.get(summon);
            let Some(&oid) = summon else { return ActionResult::failure() };

            // Format the failure message before we remove any actors.
            let failure = if player {
                let new = match me.team.get(team) {
                    Some(&Teammate::Out(x)) => state.board.actors[x].lower(),
                    Some(Teammate::In(x)) => x.desc().into(),
                    None => "your teammate".into(),
                };
                let old = state.board.actors[oid].lower();
                format!("You withdraw {}, but can't summon {}.", old, new)
            } else {
                String::default()
            };

            let okay = try_switch(state, eid, oid, team, quiet);
            if okay { return ActionResult::success(); }

            let okay = fallback && try_recall(state, eid, oid, /*quiet=*/true);
            if !okay { return ActionResult::failure(); }

            if player { state.env.ui.log.log_failure(failure); }
            ActionResult::success()
        }
        Action::Summon { team, dir } => {
            let teammate = state.board.actors[eid].team.get(team);
            let Some(Teammate::In(x)) = teammate else { return ActionResult::failure() };

            let Individual { species, cur_hp, .. } = *x;
            if cur_hp == 0 { return ActionResult::failure(); }

            let target = source + dir;
            let status = state.board.get_status(target, species.moves);
            if status != Status::Free { return ActionResult::failure(); }

            let me = &state.board.actors[eid];
            if !can_summon(&state.board, me, target) { return ActionResult::failure(); }

            let index = me.summons.len();
            let cb: CB = Box::new(move |x| summon_actor(x, eid, target, index, team));

            shout(state, eid, &format!("Go, {}!", x.desc()), None);

            let effect = effect::SummonEffect(source, target);
            state.add_effect(apply_effect(effect, FT::Summon, cb));
            ActionResult::success()
        }
        Action::Shout { summon, command } => {
            let summon = me.summons.get(summon);
            let Some(&oid) = summon else { return ActionResult::failure() };

            let done = match command {
                Command::Attack(..) => false,
                Command::Return => try_recall(state, eid, oid, /*quiet=*/false),
                Command::Switch(team) => try_switch(state, eid, oid, team, /*quiet=*/false),
            };
            if done { return ActionResult::success(); }

            let name = &state.board.actors[oid].upper();
            let message = match command {
                Command::Attack(attack, target) => {
                    let me = &state.board.actors[eid];
                    let foe = target.uid.and_then(|x| me.known.trace(x));
                    if let Some(foe) = foe.and_then(|x| x.actor()).map(|x| x.species.name) {
                        format!("{}, attack {} with {}!", name, foe, attack.name)
                    } else if target.uid.is_some() {
                        format!("{}, attack with {}!", name, attack.name)
                    } else {
                        format!("{}, use {}!", name, attack.name)
                    }
                },
                Command::Return | Command::Switch(_) => format!("{}, return!", name),
            };
            shout(state, eid, &message, Some((oid, &command)));
            ActionResult::success()
        }
    }
}

//////////////////////////////////////////////////////////////////////////////

// Animation:

fn flash_actor<T: Into<Color>>(target: Point, color: T) -> Effect {
    let frame = vec![
        Particle::shift(target, target),
        Particle::flash(target, color.into()),
    ];
    Effect::repeat(frame, UI_FLASH)
}

fn flash_tile<T: Into<Color>>(target: Point, color: T, cb: Option<CB>) -> Effect {
    let frame = vec![Particle::flash(target, color.into())];
    let mut effect = Effect::repeat(frame, UI_FLASH);
    if let Some(x) = cb { effect.sub_on_finished(x); }
    effect
}

fn apply_flash<T: Into<Color>>(source: Point, target: Point, color: T, cb: Option<CB>) -> Effect {
    let color = color.into();
    let scale = if source == target { 0. } else { 1. };
    let delay = if source == target { UI_FLASH / 2 } else { 0 };

    Effect::serial(vec![
        flash_tile(target, color, cb).scale(scale),
        flash_actor(source, color).delay(delay),
    ])
}

fn apply_noise<T: Copy + Into<Color>>(
        target: Point, color: T, text: &'static str, volume: Bound) -> Effect {
    let frame = vec![Particle::noise(target, color.into(), volume)];
    let mut effect = Effect::repeat(frame, UI_NOISE);

    for frame in 0..UI_CALLOUT_TICKS {
        let ratio = frame as f64 / UI_CALLOUT_TICKS as f64;
        let color = Color::white().fade(1. - ratio.powi(2));
        let sound = Particle::sound(target, text, color, volume);
        effect.add_particle(frame + UI_CALLOUT_DELAY, sound);
    }
    effect
}

fn apply_damage(target: Point, cb: CB) -> Effect {
    let dummy = vec![Particle::dummy(target)];
    let frame = vec![
        Particle::shift(target, target),
        Particle::flash(target, 0xff0000.into()),
    ];
    let mut effect = Effect::serial(vec![
        Effect::repeat(frame, UI_DAMAGE_FLASH),
        Effect::repeat(dummy, UI_DAMAGE_TICKS),
    ]);
    effect.sub_on_finished(cb);
    effect
}

fn apply_effect(mut effect: Effect, what: FT, callback: CB) -> Effect {
    let frame = effect.events.iter().find_map(
        |x| if x.what() == Some(what) { Some(x.frame()) } else { None });
    if let Some(frame) = frame {
        effect.add_event(effect::Event::Callback { frame, callback });
    }
    effect
}

//////////////////////////////////////////////////////////////////////////////

// State updates:

fn process_input(state: &mut State, input: Input) {
    let player = &mut state.board.actors[state.player];
    state.env.ui.process_input(player, input);
    state.input = state.env.ui.action.take().unwrap_or(Action::WaitForInput);
}

fn update_player_knowledge(state: &mut State) {
    let eid = state.player;
    let State { board, known, env, .. } = state;

    board.observe_visible_cells(eid, env);
    let player = &board.actors[eid];
    env.ui.update_focus(player);
    env.ui.update_moves(player);

    if board.get_frame().is_none() { return; }

    board.redo_effect_updates();

    swap(known, &mut board.actors[eid].known);
    board.observe_visible_cells(eid, env);
    swap(known, &mut board.actors[eid].known);

    board.undo_effect_updates();
}

fn update_state(state: &mut State) {
    let pos = state.get_player().pos;
    state.env.ui.update(pos, &mut state.env.rng);

    // The game loop is interrupted by animations, and if the player dies.
    let game_loop_active = |state: &State| {
        !state.board.animation_running() && state.get_player().cur_hp > 0
    };

    // If an Effect is active, run it, skipping frames the player can't see.
    let animated = state.board.animation_running();
    if state.advance_effect() || animated && !game_loop_active(state) {
        update_player_knowledge(state);
        return;
    }

    // Process inputs. Return true if the player has an action queued.
    let stage_input = |state: &mut State| {
        if !game_loop_active(state) { return true; }
        if !matches!(state.input, Action::WaitForInput) { return true; }

        // Automatically stage the recall action.
        let player = state.get_player();
        for (i, &oid) in player.summons.iter().enumerate() {
            let summon = &state.board.actors[oid];
            let Some(command) = &summon.command else { continue };
            if !matches!(command, Command::Return | Command::Switch(_)) { continue; }
            if !can_summon(&state.board, player, summon.pos) { continue; }

            state.input = if let Command::Switch(team) = *command {
                Action::Switch { summon: i, team, quiet: true, fallback: true }
            } else {
                Action::Recall { summon: i }
            };
            let summon = &mut state.board.actors[oid];
            summon.command = None;
            return true;
        }
        false
    };

    let mut update = animated;
    while !state.inputs.is_empty() && !stage_input(state) {
        let input = state.inputs.remove(0);
        process_input(state, input);
        update = true;
    }
    let player = &state.board.actors[state.player];
    if state.env.ui.update_target(player) { return; }

    while game_loop_active(state) {
        let rng = &mut state.env.rng;
        let board = &mut state.board;
        let Some(eid) = advance_turn(board, rng) else { break };

        let time = board.time;
        let actor = &board.actors[eid];
        let Actor { leader, player, .. } = *actor;
        if player && !stage_input(state) { break; }

        update = true;
        let action = decide_action(state, eid, leader);
        let result = commit_action(state, eid, action);
        if player && !result.success { break; }

        let board = &mut state.board;
        let Some(actor) = board.actors.get_mut(eid) else { continue };

        let Actor { pos, speed, .. } = *actor;
        actor.known.mark_turn_boundary(speed, time);

        board.time = board.time.bump();

        let trail = &mut actor.trail;
        if trail.len() == trail.capacity() { trail.pop_back(); }
        trail.push_front(Location { pos, time: board.time });

        board.active_actor = None;
        drain(actor, &result);

        state.start_effect();
    }
    if update { update_player_knowledge(state); }
}

//////////////////////////////////////////////////////////////////////////////

// State:

#[derive(Clone, Copy, Eq, PartialEq)]
pub enum GameMode { Gym, Play, Sim, Test }

pub struct Env {
    fov: FOV,
    rng: RNG,
    ui: UI,
}

pub struct State {
    board: Board,
    input: Action,
    inputs: Vec<Input>,
    player: EID,
    env: Env,

    // Used to render animations without affecting the player's Knowledge.
    known: Box<Knowledge>,

    // Auxiliary state. `debug` is an optional log enabled based on `mode`.
    debug: Option<Box<DebugFile>>,
    mode: GameMode,
}

impl Default for State {
    fn default() -> Self {
        Self::new(/*seed=*/None, GameMode::Play, /*debug=*/false)
    }
}

impl State {
    pub fn new(seed: Option<u64>, mode: GameMode, debug: bool) -> Self {
        let species = Species::get("Human");
        let size = Point(WORLD_SIZE, WORLD_SIZE);
        let rng = seed.map(RNG::seed_from_u64).unwrap_or_else(RNG::from_os_rng);

        let mut board = Board::new(size, LIGHT);
        let mut pos = Point(size.0 / 2, size.1 / 2);
        let mut rng = rng;

        loop {
            let result = mapgen(size, &mut rng);
            for x in 0..size.0 {
                for y in 0..size.1 {
                    let p = Point(x, y);
                    board.set_tile(p, Tile::get(result.get(p)));
                }
            }
            for y in 0..size.1 {
                let p = Point(0, y);
                if result.get(p) == 'R' { pos = p; }
            }
            if board.get_status(pos, species.moves) == Status::Free { break; }
        }

        AIState::new(&mut rng); // just to advance the RNG...
        let (fov, ui) = Default::default();
        let mut env = Env { fov, rng, ui };

        let eid = board.actors.allocate_eid();
        let (name, leader, player) = (Some("skishore".into()), None, true);
        let args = ActorArgs { eid, name, player, leader, species, pos };
        board.add_actor(&args, &mut env);

        let player = eid;
        let input = Action::WaitForInput;

        if matches!(mode, GameMode::Gym | GameMode::Sim | GameMode::Test) {
            board.map.entry_mut(pos).unwrap().eid = None;
            let me = &mut board.actors[player];
            *me.known = Default::default();
            me.known.mark_turn_boundary(me.speed, board.time);
            me.pos = Point(-9999, -9999);
        }

        let teammate = |name: &str| {
            let species = Species::get(name);
            let eid = board.actors.allocate_eid();
            let (cur_hp, max_hp) = (species.hp, species.hp);
            Teammate::In(Individual { eid, name: None, species, cur_hp, max_hp })
        };
        let team = [
            "Bulbasaur",
            "Charmander",
            "Squirtle",
            "Pikachu",
            "Pidgey",
            "Goldeen",
        ];
        let team: Vec<_> = team.into_iter().map(teammate).collect();
        let me = &mut board.actors[player];
        me.dir = dirs::S;
        me.team = team;

        let pos = |board: &Board, moves: TileFlags, rng: &mut RNG| {
            for _ in 0..100 {
                let Point(x, y) = size;
                let p = Point(rng.random_range(0..x), rng.random_range(0..y));
                if let Status::Free = board.get_status(p, moves) { return Some(p); }
            }
            None
        };
        for i in 0..(NUM_PREDATORS + NUM_PREY) {
            let predator = i < NUM_PREDATORS;
            let species = match (predator, i % 2) {
                (true, 0)  => "Rattata",
                (true, _)  => "Charmander",
                (false, _) => "Pidgey",
            };
            let species = Species::get(species);
            let Some(pos) = pos(&board, species.moves, &mut env.rng) else { continue };

            let eid = board.actors.allocate_eid();
            let (name, leader, player) = (None, None, false);
            let args = ActorArgs { eid, name, player, leader, species, pos };
            board.add_actor(&args, &mut env);
        }
        board.observe_visible_cells(player, &mut env);

        let ui = &mut env.ui;
        let inputs = Default::default();
        let _ = Weather::Rain(Delta(0, 64), 32);
        match WEATHER {
            Weather::Rain(angle, count) => ui.start_rain(angle, count),
            Weather::None => (),
        }
        ui.log.log("Welcome to WildsRL! Use the numpad or vikeys (h/j/k/l/y/u/b/n) to move.");

        let known = Default::default();
        let debug = if debug { Some(Default::default()) } else { None };
        Self { board, input, inputs, player, env, known, debug, mode }
    }

    pub fn add_input(&mut self, mut input: Input) {
        if let Input::Char(ch) = input && '1' <= ch && ch <= '9' {
            let mapping = ['b', 'j', 'n', 'h', '.', 'l', 'y', 'k', 'u'];
            input = Input::Char(mapping[ch as usize - '1' as usize]);
        }
        self.inputs.push(input)
    }

    pub fn update(&mut self) { update_state(self); }

    pub fn render(&self, buffer: &mut Buffer) {
        let actor = self.get_player();
        let effect = self.board.get_frame().map(|frame| {
            let known = &*self.known;
            let mask = &self.board._frame_mask;

            let mut sources = HashSet::default();
            let mut targets = HashSet::default();

            for particle in frame {
                let target = particle.point;
                let &ParticleData::Shift(source) = &particle.data else { continue };

                targets.remove(&source);
                sources.insert(source);
                targets.insert(target);
            }
            super::ui::Effect { frame, known, mask, sources, targets }
        });
        self.env.ui.render(buffer, actor, effect.as_ref());
    }

    // Private helpers:

    fn get_player(&self) -> &Actor { &self.board.actors[self.player] }

    fn record_action(&mut self, action: &Action, eid: EID) {
        if matches!(action, Action::WaitForInput) { return; }

        if self.mode == GameMode::Sim && eid != self.player {
            let pos = self.board.actors[eid].pos;
            let eid = unsafe { std::mem::transmute::<EID, u64>(eid) };
            println!("  EID {:2} @ {:>2?}: {:?}", eid, pos, action);
        }

        let Some(debug) = &mut self.debug else { return };

        let board = &self.board;
        let actor = &board.actors[eid];
        debug.record(action, board, actor);
    }

    fn record_remove(&mut self, eid: EID, pos: Point, species: &Species) {
        if self.mode == GameMode::Sim && eid != self.player {
            let eid = unsafe { std::mem::transmute::<EID, u64>(eid) };
            println!("  EID {:2}: {} @ {:>2?}: removed!", eid, species.name, pos);
        }
    }

    // Animation:

    fn add_effect(&mut self, effect: Effect) {
        self.board.add_effect(effect);
        self._execute_effect_callbacks();
    }

    fn advance_effect(&mut self) -> bool {
        if !self.board.animation_running() { return false; }

        self._advance_one_frame();
        self.start_effect()
    }

    fn start_effect(&mut self) -> bool {
        if !self.board.animation_running() { return false; }

        let pov = self.player;
        self._arm_animation_fov(pov);

        while self.board.animation_running() {
            if self.board.pov_sees_effect(pov, &mut self.env.fov) { return true; }
            if self._advance_one_frame() { self._arm_animation_fov(pov); }
        }
        false
    }

    fn _advance_one_frame(&mut self) -> bool {
        let board = &mut self.board;
        let frame = board.pop_frame().unwrap();

        board.time = board.time.bump();
        self.debug.as_mut().map(|x| x.record_frame(board, &frame));
        self._execute_effect_callbacks()
    }

    fn _arm_animation_fov(&mut self, pov: EID) {
        let Some(me) = self.board.get_actor(pov) else { return };
        self.env.fov.compute(&self.board, me);
    }

    fn _execute_effect_callbacks(&mut self) -> bool {
        let mut result = false;
        while self._execute_one_effect_callback() { result = true; }
        result
    }

    fn _execute_one_effect_callback(&mut self) -> bool {
        if !self.board.has_callback() { return false; }
        if let Some(x) = self.board.pop_callback(&mut self.env.rng) { x(self) }
        true
    }
}

//////////////////////////////////////////////////////////////////////////////

#[cfg(test)]
mod tests {
    use super::*;
    extern crate test;

    const DEBUG: bool = false;
    const BASE_SEED: u64 = 17;
    const NUM_SEEDS: u64 = 16;
    const NUM_STEPS: u64 = 1024;

    #[test]
    fn test_state_update() {
        let mut states = vec![];
        for i in 0..NUM_SEEDS {
            states.push(State::new(Some(BASE_SEED + i), GameMode::Test, DEBUG));
        }

        for index in 0..(NUM_SEEDS * NUM_STEPS) {
            let i = index as usize % states.len();
            let state = &mut states[i];

            state.inputs.push(Input::Char('.'));
            state.update();
            while state.board.get_frame().is_some() { state.update(); }
        }
    }

    #[bench]
    fn bench_state_update(b: &mut test::Bencher) {
        let mut index = 0;
        let mut states = vec![];
        for i in 0..NUM_SEEDS {
            states.push(State::new(Some(BASE_SEED + i), GameMode::Test, DEBUG));
        }

        b.iter(|| {
            let i = index % states.len();
            let state = &mut states[i];
            index += 1;

            state.inputs.push(Input::Char('.'));
            state.update();
            while state.board.get_frame().is_some() { state.update(); }
        });
    }
}
