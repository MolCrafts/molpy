//! Chain → residue → atom hierarchy and molecules — the WASM face of
//! `molrs::core::Hierarchy`.
//!
//! A residue is the atoms sharing `(chain, res_id, icode)`, a chain the
//! residues sharing `chain`, a molecule the atoms sharing `mol_id`; all in
//! order of first appearance. The selection language's `byres` / `bymol`
//! group the same way.
//!
//! # Example (JavaScript)
//!
//! ```js
//! const h = new Hierarchy(frame);
//! for (let c = 0; c < h.nChains; c++) {
//!   for (const r of h.chainResidues(c)) {
//!     console.log(h.chainId(c), h.residueName(r), h.residueId(r), h.residueAtoms(r));
//!   }
//! }
//! const residueOf = h.residueOfAtoms(); // Int32Array, -1 for no residue
//! ```

use molrs::core::hierarchy::{Chain, Molecule, Residue};
use wasm_bindgen::prelude::*;

use super::frame::Frame;

/// An index out of range, as a JS error.
fn out_of_range(what: &str, index: usize, count: usize) -> JsValue {
    JsValue::from_str(&format!("{what} {index} out of range ({count} {what}s)"))
}

fn rows(atoms: &[usize]) -> Vec<u32> {
    atoms.iter().map(|&i| i as u32).collect()
}

/// Chains, residues and molecules of one frame's atoms.
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct Hierarchy {
    inner: molrs::core::Hierarchy,
}

impl Hierarchy {
    fn residue(&self, r: usize) -> Result<&Residue, JsValue> {
        let residues = self.inner.residues();
        residues
            .get(r)
            .ok_or_else(|| out_of_range("residue", r, residues.len()))
    }

    fn chain(&self, c: usize) -> Result<&Chain, JsValue> {
        let chains = self.inner.chains();
        chains
            .get(c)
            .ok_or_else(|| out_of_range("chain", c, chains.len()))
    }

    fn molecule(&self, m: usize) -> Result<&Molecule, JsValue> {
        let molecules = self.inner.molecules();
        molecules
            .get(m)
            .ok_or_else(|| out_of_range("molecule", m, molecules.len()))
    }
}

#[wasm_bindgen]
impl Hierarchy {
    /// Index `frame`'s atoms (empty without an `atoms` block).
    ///
    /// @throws when the frame has been freed.
    #[wasm_bindgen(constructor)]
    pub fn new(frame: &Frame) -> Result<Hierarchy, JsValue> {
        frame.with_frame(|f| {
            Ok(Hierarchy {
                inner: molrs::core::Hierarchy::from_frame(f),
            })
        })
    }

    /// Number of atoms indexed.
    #[wasm_bindgen(getter, js_name = nAtoms)]
    pub fn n_atoms(&self) -> usize {
        self.inner.n_atoms()
    }

    /// Number of chains.
    #[wasm_bindgen(getter, js_name = nChains)]
    pub fn n_chains(&self) -> usize {
        self.inner.chains().len()
    }

    /// Number of residues.
    #[wasm_bindgen(getter, js_name = nResidues)]
    pub fn n_residues(&self) -> usize {
        self.inner.residues().len()
    }

    /// Number of molecules.
    #[wasm_bindgen(getter, js_name = nMolecules)]
    pub fn n_molecules(&self) -> usize {
        self.inner.molecules().len()
    }

    /// Chain `c`'s id (`""` without a `chain` column).
    #[wasm_bindgen(js_name = chainId)]
    pub fn chain_id(&self, c: usize) -> Result<String, JsValue> {
        Ok(self.chain(c)?.id.clone())
    }

    /// Chain `c`'s residues, in order of first appearance.
    #[wasm_bindgen(js_name = chainResidues)]
    pub fn chain_residues(&self, c: usize) -> Result<Vec<u32>, JsValue> {
        Ok(rows(&self.chain(c)?.residues))
    }

    /// The chain residue `r` belongs to.
    #[wasm_bindgen(js_name = residueChain)]
    pub fn residue_chain(&self, r: usize) -> Result<usize, JsValue> {
        Ok(self.residue(r)?.chain)
    }

    /// Residue `r`'s `res_id`.
    #[wasm_bindgen(js_name = residueId)]
    pub fn residue_id(&self, r: usize) -> Result<f64, JsValue> {
        Ok(self.residue(r)?.res_id as f64)
    }

    /// Residue `r`'s insertion code (`""` without an `icode` column).
    #[wasm_bindgen(js_name = residueIcode)]
    pub fn residue_icode(&self, r: usize) -> Result<String, JsValue> {
        Ok(self.residue(r)?.icode.clone())
    }

    /// Residue `r`'s `res_name` (that of its first atom; `""` without the
    /// column).
    #[wasm_bindgen(js_name = residueName)]
    pub fn residue_name(&self, r: usize) -> Result<String, JsValue> {
        Ok(self.residue(r)?.name.clone())
    }

    /// Residue `r`'s atom rows, ascending.
    #[wasm_bindgen(js_name = residueAtoms)]
    pub fn residue_atoms(&self, r: usize) -> Result<Vec<u32>, JsValue> {
        Ok(rows(&self.residue(r)?.atoms))
    }

    /// Each atom's residue, `-1` for an atom in none.
    #[wasm_bindgen(js_name = residueOfAtoms)]
    pub fn residue_of_atoms(&self) -> Vec<i32> {
        (0..self.inner.n_atoms())
            .map(|i| self.inner.residue_of(i).map_or(-1, |r| r as i32))
            .collect()
    }

    /// Molecule `m`'s `mol_id`.
    #[wasm_bindgen(js_name = moleculeId)]
    pub fn molecule_id(&self, m: usize) -> Result<f64, JsValue> {
        Ok(self.molecule(m)?.mol_id as f64)
    }

    /// Molecule `m`'s atom rows, ascending.
    #[wasm_bindgen(js_name = moleculeAtoms)]
    pub fn molecule_atoms(&self, m: usize) -> Result<Vec<u32>, JsValue> {
        Ok(rows(&self.molecule(m)?.atoms))
    }

    /// Each atom's molecule, `-1` for an atom in none.
    #[wasm_bindgen(js_name = moleculeOfAtoms)]
    pub fn molecule_of_atoms(&self) -> Vec<i32> {
        (0..self.inner.n_atoms())
            .map(|i| self.inner.molecule_of(i).map_or(-1, |m| m as i32))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use molrs::core::Block;
    use ndarray::Array1;
    use wasm_bindgen_test::*;

    fn frame() -> Frame {
        let text = |v: &[&str]| -> Vec<String> { v.iter().map(|s| s.to_string()).collect() };
        let mut atoms = Block::new();
        atoms
            .insert(
                "chain",
                Array1::from_vec(text(&["A", "A", "B"])).into_dyn(),
                None,
            )
            .unwrap();
        atoms
            .insert(
                "res_id",
                Array1::from_vec(vec![5_u64, 6, 5]).into_dyn(),
                None,
            )
            .unwrap();
        atoms
            .insert(
                "res_name",
                Array1::from_vec(text(&["ALA", "GLY", "HOH"])).into_dyn(),
                None,
            )
            .unwrap();
        let mut rs = molrs::core::Frame::new();
        rs.insert("atoms", atoms);
        Frame::from_rs(rs).unwrap()
    }

    #[wasm_bindgen_test]
    fn chains_list_their_residues_and_residues_their_atoms() {
        let h = Hierarchy::new(&frame()).unwrap();
        assert_eq!((h.n_chains(), h.n_residues(), h.n_molecules()), (2, 3, 0));
        assert_eq!(h.chain_id(1).unwrap(), "B");
        assert_eq!(h.chain_residues(0).unwrap(), [0, 1]);
        assert_eq!(h.residue_name(2).unwrap(), "HOH");
        assert_eq!(h.residue_id(1).unwrap(), 6.0);
        assert_eq!(h.residue_atoms(2).unwrap(), [2]);
        assert_eq!(h.residue_of_atoms(), [0, 1, 2]);
        assert_eq!(h.molecule_of_atoms(), [-1, -1, -1]);
    }

    #[wasm_bindgen_test]
    fn an_index_past_the_end_throws() {
        let h = Hierarchy::new(&frame()).unwrap();
        assert!(h.residue_atoms(3).is_err());
        assert!(h.chain_id(2).is_err());
    }
}
