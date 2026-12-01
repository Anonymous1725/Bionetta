use super::domains::{Int512, Uint256};
use crate::domains::{Int64, Int128, Int196, Int256};
use bnum::cast::CastFrom;

pub const BN128_CHAR: Int256 = Int256::from_radix_le(
    &[
        1, 0, 0, 240, 147, 245, 225, 67, 145, 112, 185, 121, 72, 232, 51, 40, 93, 88, 129, 129,
        182, 69, 80, 184, 41, 160, 49, 225, 114, 78, 100, 48,
    ],
    256,
)
.unwrap();
pub const BN128_CHAR_INT512: Int512 = Int512::from_radix_le(
    &[
        1, 0, 0, 240, 147, 245, 225, 67, 145, 112, 185, 121, 72, 232, 51, 40, 93, 88, 129, 129,
        182, 69, 80, 184, 41, 160, 49, 225, 114, 78, 100, 48,
    ],
    256,
)
.unwrap();

pub const RELU_VALUE: u64 = 4;
pub const FIELD_BITS: usize = 254;
pub const FIELD_CHAR: Int256 = BN128_CHAR;
pub const FIELD_CHAR_INT512: Int512 = BN128_CHAR_INT512;

pub const BN128_MINUS_ONE_UNSG: Uint256 = Int256::from_radix_le(
    &[
        0, 0, 0, 240, 147, 245, 225, 67, 145, 112, 185, 121, 72, 232, 51, 40, 93, 88, 129, 129,
        182, 69, 80, 184, 41, 160, 49, 225, 114, 78, 100, 48,
    ],
    256,
)
.unwrap()
.cast_unsigned();

pub const fn chunk_num(chunk_size: usize) -> usize {
    (FIELD_BITS - 1) / chunk_size
}

pub trait FieldUnsign {
    fn to_field_unsign(&self) -> Uint256;
}

impl FieldUnsign for Int64 {
    fn to_field_unsign(&self) -> Uint256 {
        let mut conv: Int256 = Int256::cast_from(*self);
        if conv < Int256::ZERO {
            conv = conv + FIELD_CHAR;
        }
        conv.cast_unsigned()
    }
}
impl FieldUnsign for Int128 {
    fn to_field_unsign(&self) -> Uint256 {
        let mut conv: Int256 = Int256::cast_from(*self);
        if conv < Int256::ZERO {
            conv = conv + FIELD_CHAR;
        }
        conv.cast_unsigned()
    }
}
impl FieldUnsign for Int196 {
    fn to_field_unsign(&self) -> Uint256 {
        let mut conv: Int256 = Int256::cast_from(*self);
        if conv < Int256::ZERO {
            conv = conv + FIELD_CHAR;
        }
        conv.cast_unsigned()
    }
}
impl FieldUnsign for Int256 {
    fn to_field_unsign(&self) -> Uint256 {
        let mut conv: Int256 = Int256::cast_from(*self);
        if conv < Int256::ZERO {
            conv = conv + FIELD_CHAR;
        }
        conv.cast_unsigned()
    }
}

pub trait DeserializeWeight {
    fn deserialize_weight(&self) -> Int256;
}

impl DeserializeWeight for [u64; 4] {
    /// Creates Int256 from slice.
    /// ## CAUTION
    /// This function assumes that slice is size of 4 and underying bits are in 2's complement representation
    fn deserialize_weight(&self) -> Int256 {
        Int256::from_bits(Uint256::from_digits(*self))
    }
}
