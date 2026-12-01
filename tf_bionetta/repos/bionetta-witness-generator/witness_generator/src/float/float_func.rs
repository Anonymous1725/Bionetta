use traits::domains::{Int256, Uint256};
use traits::numeric::FIELD_BITS;

pub fn inverse(value: Int256, prec: u8) -> Int256 {
    if value.eq(&Int256::ZERO) {
        return Int256::ZERO;
    }
    let mut l: Int256 = Int256::ONE;
    let tmp: Int256 = Int256::ONE << (prec << 1);
    let mut r: Int256 = tmp;
    let mut res: Int256 = (l + r) >> 1;

    // NOTE: Don't put a `loop` keyword here, otherwise eternal cycle
    while l < r {
        if (res * value - tmp).abs() > ((res + Int256::ONE) * value - tmp).abs() {
            l = res;
            res = ((l + r) >> 1) + ((l + r) & Int256::ONE);
        } else if (res * value - tmp).abs() > ((res - Int256::ONE) * value - tmp).abs() {
            r = res;
            res = (l + r) >> 1;
        } else {
            break;
        }
    }
    res
}

//pub fn sqrt(value: Int256) -> Int256
//where
//    Int256: Integer,
//{
//    if value.eq(&Int256::ZERO) {
//        return value;
//    }
//    let mut l: Int256 = Int256::ONE;
//    let mut r: Int256 = value;
//    let mut res: Int256 = (l + r) >> 1;
//    while l < r {
//        let res_square: Int256 = res * res - value;
//        let res_double: Int256 = res << 1;
//        if res_square.abs() > (res_square + res_double + Int256::ONE).abs() {
//            l = res;
//            res = l + r;
//            res = (res >> 1) + (res & Int256::ONE);
//        } else if res_square.abs() > (res_square - res_double + Int256::ONE).abs() {
//            r = res;
//            res = (l + r) >> 1;
//        } else {
//            return res;
//        }
//    }
//    res
//}

/// Nearest integer to value's sqrt
pub fn sqrt(value: Int256) -> Int256 {
    if value.eq(&Int256::ZERO) {
        return value;
    }
    let mut bottom: Int256 = Int256::ONE;
    let mut end: Int256 = Int256::ONE << ((value.bits() >> 1) + 1) as u8;
    let mut next: Int256;
    let mut prod: Int256;

    while end - bottom > Int256::ONE {
        next = (end + bottom) >> 1;
        prod = next * next;
        if prod > value {
            end = next;
        } else {
            bottom = next;
        }
    }

    let prod1 = bottom * bottom;
    let prod2 = end * end;
    if value - prod1 < prod2 - value {
        bottom
    } else {
        end
    }
}

pub fn abs_in_bits(inp: Int256) -> [u8; FIELD_BITS - 1] {
    let mut bits: [u8; FIELD_BITS - 1] = [0; FIELD_BITS - 1];
    let treshold: usize = FIELD_BITS - 1;
    let abs: Int256 = inp.abs();
    let mut bit: Int256 = Int256::ONE;
    for i in 0..treshold {
        bits[i] = (abs & bit).eq(&bit) as u8;
        bit = bit << 1;
    }
    bits
}

pub fn abs_in_bits1(inp: Int256) -> [u8; FIELD_BITS - 1] {
    let mut bits = [0; 256];
    let mut digits = *(inp.cast_unsigned().digits());

    for i in 0..64 {
        bits[i] = (digits[0] & 1) as u8;
        bits[i + 64] = (digits[1] & 1) as u8;
        bits[i + 128] = (digits[2] & 1) as u8;
        bits[i + 192] = (digits[3] & 1) as u8;

        digits[0] >>= 1;
        digits[1] >>= 1;
        digits[2] >>= 1;
        digits[3] >>= 1;
    }

    unsafe { *(&bits as *const [u8; 256] as *const [u8; FIELD_BITS - 1]) }
}

pub fn abs_in_chunks<const CHUNK_SIZE: usize, const CHUNK_NUM: usize>(
    inp: Int256,
) -> [u32; CHUNK_NUM] {
    let mut chunks: [u32; CHUNK_NUM] = [0; CHUNK_NUM];

    let abs: Int256 = inp.abs();
    let mut buffer: u32;
    let mut copy: Int256 = abs;
    for i in 0..CHUNK_NUM {
        buffer = 0;
        for j in 0..CHUNK_SIZE {
            buffer |= ((copy & Int256::ONE == Int256::ONE) as u32) << j as u8;
            copy = copy >> 1;
        }
        chunks[i] = buffer;
    }
    chunks
}

// NOTE: Need to test it, but blazzingly faster
// It is unstable because the chunk_num function in Rust returns 256 // CHUNK_FOR_NUM.
// For example, in Circom, 253 // 15 = 16, but with this function, 256 // 15 = 17.
pub fn abs_chunks<const CHUNK_SIZE: usize, const CHUNK_NUM: usize>(
    inp: Uint256,
) -> [u32; CHUNK_NUM] {
    let LOW_SHIFT = 64 % CHUNK_SIZE;
    let HIGH_SHIFT = 64 - LOW_SHIFT;
    let FULL_CHUNKS = 64 / CHUNK_SIZE;
    let BIT_MASK = u64::MAX >> (64 - CHUNK_SIZE);

    let digits = inp.digits();
    let mut res = [0_u32; CHUNK_NUM];

    let mut e1 = digits[0];
    let h1 = digits[0] >> HIGH_SHIFT;

    let mut e2 = h1 | (digits[1] << (LOW_SHIFT));
    let h2 = digits[1] >> (HIGH_SHIFT - LOW_SHIFT);

    let mut e3 = h2 | (digits[2] << (2 * LOW_SHIFT));
    let h3 = digits[2] >> (HIGH_SHIFT - 2 * LOW_SHIFT);

    let mut e4 = h3 | (digits[3] << (3 * LOW_SHIFT));
    let h4 = digits[3] >> (HIGH_SHIFT - 3 * LOW_SHIFT);

    for i in 0..FULL_CHUNKS {
        res[i] = (e1 & BIT_MASK) as u32;
        res[FULL_CHUNKS + i] = (e2 & BIT_MASK) as u32;
        res[2 * FULL_CHUNKS + i] = (e3 & BIT_MASK) as u32;
        res[3 * FULL_CHUNKS + i] = (e4 & BIT_MASK) as u32;

        e1 >>= CHUNK_SIZE;
        e2 >>= CHUNK_SIZE;
        e3 >>= CHUNK_SIZE;
        e4 >>= CHUNK_SIZE;
    }

    res[CHUNK_NUM - 1] = (h4 & BIT_MASK) as u32;

    res
}
