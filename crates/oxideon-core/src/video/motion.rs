//! Block-matching motion estimation ([`block_match_sad`]) for frame interpolation.

use crate::error::{Error, Result};

/// Full-search block matching by sum of absolute differences.
///
/// `a` and `b` are row-major `h x w` luma frames with `h` and `w` multiples of `block`. For each block of `a` (in
/// row-major block order) returns the displacement `(dy, dx)`, `|dy|, |dx| <= search`, whose block in `b` has the
/// smallest SAD; candidates leaving the frame are skipped and ties keep the first one in `dy`-then-`dx` scan order.
pub fn block_match_sad(a: &[f64], b: &[f64], h: usize, w: usize, block: usize, search: usize) -> Result<Vec<(i64, i64)>> {
    if block == 0 || h % block != 0 || w % block != 0 || a.len() != h * w || b.len() != h * w {
        return Err(Error::Msg(format!(
            "block_match_sad: need h x w frames (h = {h}, w = {w}) that are whole multiples of block = {block}"
        )));
    }
    let s = search as i64;
    let (hi, wi, bi) = (h as i64, w as i64, block as i64);
    let mut out = Vec::with_capacity((h / block) * (w / block));
    for by in (0..h).step_by(block) {
        for bx in (0..w).step_by(block) {
            let mut best = f64::INFINITY;
            let mut mv = (0i64, 0i64);
            for dy in -s..=s {
                let yy = by as i64 + dy;
                if yy < 0 || yy + bi > hi {
                    continue;
                }
                for dx in -s..=s {
                    let xx = bx as i64 + dx;
                    if xx < 0 || xx + bi > wi {
                        continue;
                    }
                    let mut sad = 0.0;
                    for r in 0..block {
                        let ra = (by + r) * w + bx;
                        let rb = (yy as usize + r) * w + xx as usize;
                        for c in 0..block {
                            sad += (a[ra + c] - b[rb + c]).abs();
                        }
                        if sad >= best {
                            break; // cannot win any more
                        }
                    }
                    if sad < best {
                        best = sad;
                        mv = (dy, dx);
                    }
                }
            }
            out.push(mv);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::block_match_sad;

    #[test]
    fn finds_a_known_shift() {
        let (h, w) = (16usize, 16usize);
        let img = |y: i64, x: i64| ((y * 7 + x * 13) % 17) as f64 + ((x * y) % 5) as f64 * 0.37;
        let a: Vec<f64> = (0..h * w).map(|i| img((i / w) as i64, (i % w) as i64)).collect();
        // b(y, x) = a(y - 2, x + 1): the block content of a at (y, x) sits at (y + 2, x - 1) in b
        let b: Vec<f64> = (0..h * w).map(|i| img((i / w) as i64 - 2, (i % w) as i64 + 1)).collect();
        let mv = block_match_sad(&a, &b, h, w, 8, 3).unwrap();
        assert_eq!(mv[1], (2, -1)); // top-right block: the shifted copy stays inside the frame
        assert!(block_match_sad(&a, &b, 15, 16, 8, 3).is_err());
    }
}
