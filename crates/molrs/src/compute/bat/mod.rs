//! Bond-angle-torsion (BAT) coordinates following MDAnalysis.analysis.bat.BAT.
//!
//! Build the order once per molecule. Both transforms use the same input rows.
//! ```
//! use molrs::compute::{BatOrder, BatOrderInput, Bat, BatInput, BatCartesian, BatCartesianInput, Compute};
//! use ndarray::array;
//! let order = BatOrder.compute(BatOrderInput {
//!     masses: array![16.,12.,1.].view(), bonds: &[[0,1],[1,2]], initial_atom: None,
//! }).unwrap();
//! let positions = array![[[0.,0.,0.],[0.,0.,1.],[1.,0.,1.]]];
//! let bat = Bat.compute(BatInput { order: &order, positions: positions.view(), boxes: None }).unwrap();
//! let xyz = BatCartesian.compute(BatCartesianInput {
//!     order: &order, coordinates: bat.coordinates.view(),
//! }).unwrap();
//! assert!((&xyz.positions - &positions).iter().all(|v| v.abs() < 1e-12));
//! ```
mod order;
mod transform;
pub use order::*;
pub use transform::*;

#[cfg(test)]
mod tests;
