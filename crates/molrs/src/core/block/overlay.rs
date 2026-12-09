//! Same-row overlay of one block onto another.

use super::{Block, BlockError};

impl Block {
    /// A new block holding `top`'s columns over this one's: every column of
    /// `self` that `top` lacks, plus every column of `top` — the same rows
    /// described by two sources, `top` winning a column both carry.
    ///
    /// - **Columns** keep `self`'s order; a column `top` replaces stays where
    ///   it was, and `top`'s other columns follow in `top`'s order (a map
    ///   update).
    /// - **Declarations** travel with the column that wins: its validity
    ///   mask, [precision](Self::set_precision) and
    ///   [target](Self::set_target). A replaced column keeps none of the
    ///   replaced one's.
    /// - **Structural shape** is `top`'s when it declares one, else `self`'s.
    ///
    /// Neither operand is modified; columns are shared copy-on-write, as with
    /// [`Clone`].
    ///
    /// # Errors
    ///
    /// [`BlockError::Validation`] when the two blocks differ in
    /// [`n_rows`](Self::n_rows), or both declare a structural shape and the
    /// shapes differ.
    ///
    /// # Examples
    ///
    /// ```
    /// use molrs::core::Block;
    /// use molrs::op::F;
    /// use ndarray::Array1;
    ///
    /// let mut structure = Block::new();
    /// structure.insert("x", Array1::from_vec(vec![0.0 as F, 0.0]).into_dyn(), None).unwrap();
    /// structure.insert("mass", Array1::from_vec(vec![12.0 as F, 16.0]).into_dyn(), None).unwrap();
    /// let mut coords = Block::new();
    /// coords.insert("x", Array1::from_vec(vec![1.5 as F, 2.5]).into_dyn(), None).unwrap();
    ///
    /// let out = structure.overlay(&coords).unwrap();
    /// assert_eq!(out.keys().collect::<Vec<_>>(), ["x", "mass"]);
    /// let x = out.get("x").and_then(|c| c.get::<F>()).unwrap();
    /// assert_eq!(x.iter().copied().collect::<Vec<F>>(), [1.5, 2.5]);
    /// ```
    pub fn overlay(&self, top: &Block) -> Result<Block, BlockError> {
        let (rows, top_rows) = (self.n_rows.unwrap_or(0), top.n_rows.unwrap_or(0));
        if rows != top_rows {
            return Err(BlockError::validation(format!(
                "cannot overlay {top_rows} rows onto {rows}"
            )));
        }
        if let (Some(shape), Some(top_shape)) = (&self.shape, &top.shape)
            && shape != top_shape
        {
            return Err(BlockError::validation(format!(
                "cannot overlay a block of shape {top_shape:?} onto one of shape {shape:?}"
            )));
        }
        let mut out = self.clone();
        for (key, col) in &top.map {
            out.validity.shift_remove(key);
            out.precision.shift_remove(key);
            out.targets.shift_remove(key);
            out.map.insert(key.clone(), col.clone());
            if let Some(mask) = top.validity.get(key) {
                out.validity.insert(key.clone(), mask.clone());
            }
            if let Some(&precision) = top.precision.get(key) {
                out.precision.insert(key.clone(), precision);
            }
            if let Some(target) = top.targets.get(key) {
                out.targets.insert(key.clone(), target.clone());
            }
        }
        out.n_rows = self.n_rows.or(top.n_rows);
        out.shape = top.shape.clone().or_else(|| self.shape.clone());
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Block, BlockError};
    use crate::op::F;
    use ndarray::Array1;

    fn floats(values: &[F]) -> ndarray::ArrayD<F> {
        Array1::from_vec(values.to_vec()).into_dyn()
    }

    fn strings(values: &[&str]) -> ndarray::ArrayD<String> {
        Array1::from_iter(values.iter().map(|s| s.to_string())).into_dyn()
    }

    fn numbers(block: &Block, key: &str) -> Vec<F> {
        block.get(key).unwrap().to_numbers().unwrap()
    }

    #[test]
    fn overlay_takes_tops_columns_and_keeps_the_rest_in_place() {
        let mut below = Block::new();
        below.insert("x", floats(&[1.0, 2.0]), None).unwrap();
        below.insert("element", strings(&["C", "O"]), None).unwrap();
        let mut top = Block::new();
        top.insert("mass", floats(&[12.0, 16.0]), None).unwrap();
        top.insert("x", floats(&[9.0, 8.0]), None).unwrap();

        let out = below.overlay(&top).unwrap();

        // `x` keeps its place among `below`'s columns; `mass` is appended.
        assert_eq!(out.keys().collect::<Vec<_>>(), ["x", "element", "mass"]);
        assert_eq!(numbers(&out, "x"), [9.0, 8.0]);
        assert_eq!(numbers(&out, "mass"), [12.0, 16.0]);
        let element = out.get("element").and_then(|c| c.get::<String>()).unwrap();
        assert_eq!(element.iter().collect::<Vec<_>>(), ["C", "O"]);
        assert_eq!(out.n_rows(), Some(2));
        // Neither operand changed.
        assert_eq!(numbers(&below, "x"), [1.0, 2.0]);
        assert_eq!(top.len(), 2);
    }

    #[test]
    fn overlay_carries_each_columns_own_mask_precision_and_target() {
        let mut below = Block::new();
        below.insert("x", floats(&[0.5, 1.5]), None).unwrap();
        below.set_precision("x", 1e-3).unwrap();
        below
            .insert("charge", floats(&[0.1, 0.0]), Some(vec![true, false]))
            .unwrap();
        below
            .insert("atom", Array1::from_vec(vec![0_u64, 1]).into_dyn(), None)
            .unwrap();
        below.set_target("atom", "atoms").unwrap();

        let mut top = Block::new();
        // Top's `x` declares no precision and is null at row 0.
        top.insert("x", floats(&[0.0, 2.5]), Some(vec![false, true]))
            .unwrap();
        // Top's `atom` indexes another block.
        top.insert("atom", Array1::from_vec(vec![1_u64, 0]).into_dyn(), None)
            .unwrap();
        top.set_target("atom", "/frame/atoms").unwrap();
        top.insert("mass", floats(&[1.0, 2.0]), None).unwrap();
        top.set_precision("mass", 1e-2).unwrap();

        let out = below.overlay(&top).unwrap();

        assert_eq!(out.precision("x"), None);
        assert_eq!(out.validity("x"), Some(&[false, true][..]));
        assert_eq!(out.validity("charge"), Some(&[true, false][..]));
        assert_eq!(out.target("atom"), Some("/frame/atoms"));
        assert_eq!(out.precision("mass"), Some(1e-2));
        assert_eq!(out.validity("mass"), None);
    }

    #[test]
    fn overlay_refuses_a_row_count_mismatch() {
        let mut below = Block::new();
        below.insert("x", floats(&[1.0, 2.0]), None).unwrap();
        let mut top = Block::new();
        top.insert("x", floats(&[1.0, 2.0, 3.0]), None).unwrap();
        let err = below.overlay(&top).unwrap_err();
        assert!(matches!(err, BlockError::Validation { .. }), "{err}");
        assert!(err.to_string().contains("3 rows onto 2"), "{err}");
    }

    #[test]
    fn overlay_refuses_two_different_structural_shapes() {
        let mut below = Block::new();
        below.insert("rho", floats(&[0.0; 6]), None).unwrap();
        below.set_shape(&[2, 3]).unwrap();
        let mut top = Block::new();
        top.insert("phi", floats(&[1.0; 6]), None).unwrap();
        top.set_shape(&[3, 2]).unwrap();
        let err = below.overlay(&top).unwrap_err();
        assert!(err.to_string().contains("[3, 2]"), "{err}");
    }

    #[test]
    fn overlay_takes_tops_structural_shape_or_keeps_the_one_below() {
        let mut grid = Block::new();
        grid.insert("rho", floats(&[0.0; 6]), None).unwrap();
        grid.set_shape(&[2, 3]).unwrap();
        let mut table = Block::new();
        table.insert("phi", floats(&[1.0; 6]), None).unwrap();

        assert_eq!(
            table.overlay(&grid).unwrap().structural_shape(),
            Some(&[2, 3][..])
        );
        assert_eq!(
            grid.overlay(&table).unwrap().structural_shape(),
            Some(&[2, 3][..])
        );
        assert_eq!(table.overlay(&table).unwrap().structural_shape(), None);
    }
}
