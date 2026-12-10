//! Domain checks the stages and couplings share.

use crate::op::F;

/// `value` is finite and `> 0`, else an error naming `owner` and `field`.
pub(super) fn positive(owner: &str, field: &str, value: F) -> Result<(), String> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(format!("{owner}: {field} must be > 0, got {value}"))
    }
}

/// `value` is finite and `>= 0`, else an error naming `owner` and `field`.
pub(super) fn non_negative(owner: &str, field: &str, value: F) -> Result<(), String> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(format!("{owner}: {field} must be >= 0, got {value}"))
    }
}

/// `value` is `>= 1`, else an error naming `owner` and `field`.
pub(super) fn at_least_one(owner: &str, field: &str, value: u64) -> Result<(), String> {
    if value >= 1 {
        Ok(())
    } else {
        Err(format!("{owner}: {field} must be >= 1, got 0"))
    }
}
