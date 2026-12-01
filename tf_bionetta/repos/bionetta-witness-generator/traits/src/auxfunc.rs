use std::alloc::{Layout, alloc_zeroed};

use crate::{
    domains::{Int256, Int512},
    numeric::{FIELD_CHAR, FIELD_CHAR_INT512, FieldUnsign},
};
use bnum::cast::CastFrom;

/// stolen from https://docs.rs/modinverse/latest/src/modinverse/lib.rs.html#28-36
fn egcd(a: Int256, b: Int256) -> (Int256, Int256, Int256) {
    if a.eq(&Int256::ZERO) {
        (b, Int256::ZERO, Int256::ONE)
    } else {
        let (g, x, y) = egcd(b % a, a);
        (g, y - (b / a) * x, x)
    }
}

pub fn mod_inverse(value: Int256) -> Int256 {
    let abs = value.to_field_unsign().cast_signed();
    let inv: Int256 = egcd(abs, FIELD_CHAR).1;
    inv.to_field_unsign().cast_signed()
}

pub fn field_mult(lhs: Int256, rhs: Int256) -> Int256 {
    let lhs_c: Int512 = Int512::cast_from(lhs);
    let rhs_c: Int512 = Int512::cast_from(rhs);
    let prod: Int512 = lhs_c * rhs_c;
    let reduced = prod % FIELD_CHAR_INT512;

    Int256::cast_from(reduced)
}

pub fn field_sum(lhs: Int256, rhs: Int256) -> Int256 {
    (lhs + rhs) % FIELD_CHAR
}

pub fn push_index(counter: &mut u32) -> String {
    let out: String = (*counter).to_string();
    *counter += 1;
    out
}

pub fn new_on_heap<Model>() -> Box<Model> {
    unsafe {
        let layout = Layout::new::<Model>();
        let ptr = alloc_zeroed(layout) as *mut Model;
        if ptr.is_null() {
            panic!("Failed to allocate memory");
        }
        Box::from_raw(ptr)
    }
}
