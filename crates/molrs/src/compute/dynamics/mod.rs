//! Space–time dynamics: the van Hove function and pair presence. Plain time
//! correlations are [`Correlator`](crate::compute::Correlator)'s; survival
//! correlations are [`Survival`](crate::compute::Survival) on a [`Presence`].
//!
//! | Method | Input | Output |
//! |--------|-------|--------|
//! | [`VanHove`] | unwrapped trajectory + boxes | [`VanHoveResult`] — self/distinct G(r, t) |
//! | [`PairPresence`] | one neighbour table per frame | [`Presence`] — 0/1 series per pair, for [`Survival`](crate::compute::Survival) |

mod contact_survival;
mod coordination_environment;
mod presence;
mod site_exchange;
mod van_hove;

pub use contact_survival::{ContactFrame, ContactSurvival, ContactSurvivalAccumulator};
pub use coordination_environment::{
    CoordinationEnvironment, CoordinationEnvironmentInput, CoordinationEnvironmentResult,
};
pub use presence::{PairPresence, PairPresenceInput, Presence};
pub use site_exchange::{SiteExchange, SiteExchangeInput, SiteExchangeResult};
pub use van_hove::{VanHove, VanHoveInput, VanHoveResult};
