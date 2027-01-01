use std::collections::VecDeque;
use std::iter::FusedIterator;
use std::num::NonZeroU64;
use std::ops::{Index, IndexMut};
use std::rc::Rc;

use crate::static_assert_size;
use crate::base::point::{Delta, Point, dirs};
use crate::base::util::{HashMap, RNG, sample};

use super::ai::AIState;
use super::dex::{Attack, Species};
use super::event::{Location, UID};
use super::game::MOVE_TIMER;
use super::knowledge::Knowledge;

//////////////////////////////////////////////////////////////////////////////

const SCENT_TRAIL_SIZE: usize = 64;
const SCENT_SPREAD: f64 = 1.;
const SCENT_DECAY: f64 = 1.;
const SCENT_BASE: f64 = 0.25;

//////////////////////////////////////////////////////////////////////////////

// Command:

#[derive(Clone, Copy, Debug)]
pub struct AttackTarget {
    pub uid: Option<UID>,
    pub loc: Location,
}

#[derive(Clone, Copy, Debug)]
pub enum Command {
    Attack(&'static Attack, AttackTarget),
    Switch(usize),
    Return,
}

//////////////////////////////////////////////////////////////////////////////

// Teammate:

pub struct Individual {
    pub eid: EID,
    pub name: Option<Rc<str>>,
    pub species: &'static Species,
    pub cur_hp: i32,
    pub max_hp: i32,
}

pub enum Teammate {
    In(Individual),
    Out(EID),
}

impl Individual {
    pub fn desc(&self) -> &str {
        self.name.as_ref().map_or(self.species.name, |x| &**x)
    }
}

//////////////////////////////////////////////////////////////////////////////

// Actor:

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AttackOrder { All, Hostile, None }

pub struct ActorArgs {
    pub eid: EID,
    pub name: Option<Rc<str>>,
    pub player: bool,
    pub leader: Option<EID>,
    pub species: &'static Species,
    pub pos: Point,
}

pub struct Actor {
    pub eid: EID,
    pub name: Option<Rc<str>>,
    pub species: &'static Species,
    pub known: Box<Knowledge>,
    pub ai: Box<AIState>,
    pub cur_hp: i32,
    pub max_hp: i32,
    pub speed: f64,
    pub move_timer: i32,
    pub turn_timer: i32,

    // Location:
    pub pos: Point,
    pub dir: Delta,
    pub trail: VecDeque<Location>,

    // Team:
    pub leader: Option<EID>,
    pub command: Option<Command>,
    pub summons: Vec<EID>,
    pub team: Vec<Teammate>,
    pub order: AttackOrder,

    // Flags:
    pub asleep: bool,
    pub player: bool,
    pub sneaking: bool,
}

impl Actor {
    fn new(args: &ActorArgs, rng: &mut RNG) -> Self {
        Self {
            eid: args.eid,
            name: args.name.clone(),
            species: args.species,
            known: Default::default(),
            ai: Box::new(AIState::new(rng)),
            cur_hp: args.species.hp,
            max_hp: args.species.hp,
            speed: args.species.speed,
            move_timer: if args.leader.is_some() { MOVE_TIMER } else { 0 },
            turn_timer: 0,

            // Location:
            pos: args.pos,
            dir: *sample(&dirs::ALL, rng),
            trail: VecDeque::with_capacity(SCENT_TRAIL_SIZE),

            // Team:
            leader: args.leader,
            command: None,
            summons: vec![],
            team: vec![],
            order: AttackOrder::Hostile,

            // Flags:
            asleep: false,
            player: args.player,
            sneaking: false,
        }
    }

    // Text formatting:

    pub fn lower(&self) -> String { self.describe(/*upper=*/false) }

    pub fn upper(&self) -> String { self.describe(/*upper=*/true) }

    fn describe(&self, upper: bool) -> String {
        let you = if upper { "You" } else { "you" };
        let the = if upper { "The" } else { "the" };

        if self.player { return you.into() };
        if let Some(x) = &self.name { return x.as_ref().into(); }

        let name = self.species.name;
        if self.leader.is_some() { name.into() } else { format!("{} wild {}", the, name) }
    }

    // Getters:

    pub fn hidden_by_cover(&self) -> bool {
        self.sneaking || !self.species.human()
    }

    pub fn hp_fraction(&self) -> f64 {
        self.cur_hp as f64 / std::cmp::max(self.max_hp, 1) as f64
    }

    pub fn get_scent_trail(&self, p: Point) -> impl Iterator<Item = (&Location, f64)> {
        let base = SCENT_BASE;
        let dropoff = 1. - SCENT_DECAY / (SCENT_TRAIL_SIZE as f64);
        let mut scale = 1.;

        self.trail.iter().enumerate().map(move |(i, loc)| {
            let variance = SCENT_SPREAD * (1. + 1. * i as f64);
            let l2_squared = (loc.pos - p).len_l2_squared() as f64;
            let num = (-l2_squared / (2. * variance)).exp();
            let den = (std::f64::consts::TAU * variance).sqrt();
            let scent = base * num / den * scale;

            scale *= dropoff;

            (loc, scent)
        })
    }

    pub fn to_individual(&self) -> Individual {
        let name = self.name.as_ref().map(Rc::clone);
        let Self { eid, species, cur_hp, max_hp, .. } = *self;
        Individual { eid, name, species, cur_hp, max_hp }
    }

    // Mutators:

    pub fn face_direction(&mut self, dir: Delta) {
        if dir != dirs::NONE { self.dir = dir; }
    }
}

//////////////////////////////////////////////////////////////////////////////

// EID:

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct EID(NonZeroU64);
static_assert_size!(Option<EID>, 8);

//////////////////////////////////////////////////////////////////////////////

// ActorMap:

#[derive(Default)]
pub struct ActorMap {
    map: HashMap<EID, Actor>,
    next: Option<EID>,
    order: Vec<EID>,
}

impl ActorMap {
    pub fn allocate_eid(&mut self) -> EID {
        let result = self.next.unwrap_or(EID(NonZeroU64::MIN));
        self.next = Some(EID(result.0.checked_add(1).unwrap()));
        result
    }

    pub fn add(&mut self, args: &ActorArgs, rng: &mut RNG) {
        let eid = args.eid;
        let prev = self.map.insert(eid, Actor::new(args, rng));
        assert!(prev.is_none());
        self.order.push(eid);
        self.order.sort();
    }

    pub fn remove(&mut self, eid: EID) -> Option<Actor> {
        self.order.retain(|&x| x != eid);
        self.map.remove(&eid)
    }

    pub fn clear(&mut self) { *self = Default::default() }

    pub fn get(&self, eid: EID) -> Option<&Actor> { self.map.get(&eid) }

    pub fn get_mut(&mut self, eid: EID) -> Option<&mut Actor> { self.map.get_mut(&eid) }

    pub fn has(&self, eid: EID) -> bool { self.map.contains_key(&eid) }

    pub fn iter(&self) -> Iter<'_> {
        Iter(&self.map, self.order.iter())
    }

    pub fn iter_mut(&mut self) -> IterMut<'_> {
        IterMut(&mut self.map, self.order.iter())
    }
}

impl Index<EID> for ActorMap {
    type Output = Actor;
    fn index(&self, eid: EID) -> &Self::Output {
        self.get(eid).unwrap()
    }
}

impl IndexMut<EID> for ActorMap {
    fn index_mut(&mut self, eid: EID) -> &mut Self::Output {
        self.get_mut(eid).unwrap()
    }
}

impl<'a> IntoIterator for &'a ActorMap {
    type Item = (EID, &'a Actor);
    type IntoIter = Iter<'a>;
    fn into_iter(self) -> Self::IntoIter { self.iter() }
}


impl<'a> IntoIterator for &'a mut ActorMap {
    type Item = (EID, &'a mut Actor);
    type IntoIter = IterMut<'a>;
    fn into_iter(self) -> Self::IntoIter { self.iter_mut() }
}

//////////////////////////////////////////////////////////////////////////////

// ActorMap iterators

pub struct Iter<'a>(&'a HashMap<EID, Actor>, std::slice::Iter<'a, EID>);

pub struct IterMut<'a>(*mut HashMap<EID, Actor>, std::slice::Iter<'a, EID>);

impl<'a> FusedIterator for Iter<'a> {}

impl<'a> FusedIterator for IterMut<'a> {}

impl<'a> Iterator for Iter<'a> {
    type Item = (EID, &'a Actor);
    fn next(&mut self) -> Option<Self::Item> {
        self.1.next().map(|&x| (x, &self.0[&x]))
    }
}

// SAFETY: add and remove ensure that EIDs in ActorMap.order are unique.
impl<'a> Iterator for IterMut<'a> {
    type Item = (EID, &'a mut Actor);
    fn next(&mut self) -> Option<Self::Item> {
        self.1.next().map(|&x| (x, unsafe { &mut *self.0 }.get_mut(&x).unwrap()))
    }
}
