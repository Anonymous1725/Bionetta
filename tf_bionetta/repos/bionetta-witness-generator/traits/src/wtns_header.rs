use std::ptr;

use crate::domains::Uint256;

/// SUPPOSED STRUCTURE OF WTNS FILE
/// Magic bytes declared above +
/// 4 bytes for number of coordinates in witness vector +
/// 4 unknown bytes which always seems to be 0x 02 00 00 00 +
/// 8 bytes for number of coordintes in witness vector * 32 +
/// all witness values in form of 32-byte scalar
const MAGIC_BYTES: [u8; 60] = [
    0x77, 0x74, 0x6E, 0x73, 0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x28, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0xF0,
    0x93, 0xF5, 0xE1, 0x43, 0x91, 0x70, 0xB9, 0x79, 0x48, 0xE8, 0x33, 0x28, 0x5D, 0x58, 0x81, 0x81,
    0xB6, 0x45, 0x50, 0xB8, 0x29, 0xA0, 0x31, 0xE1, 0x72, 0x4E, 0x64, 0x30,
];

/// LEN is 32 * size of wtns vector + header bytes
pub fn get_wtns_bytes(wtns_vec: Vec<Uint256>) -> Vec<u8> {
    let len = ((wtns_vec.len() << 5) + 76) as u64;
    let mut out: Vec<u8> = vec![0; len as usize];

    for i in 0..60 {
        out[i] = MAGIC_BYTES[i];
    }

    let wtns_count = ((len - 76) >> 5).to_le_bytes();
    let wtns_bytes_count = (len - 76).to_le_bytes();

    for i in 0..4 {
        out[60 + i] = wtns_count[i];
        out[68 + i] = wtns_bytes_count[i];
        out[72 + i] = wtns_bytes_count[4 + i];
    }
    out[64] = 0x02;

    unsafe {
        ptr::copy_nonoverlapping(
            wtns_vec.as_ptr() as *const u8,
            &mut out[76] as *mut u8,
            wtns_vec.len() << 5,
        );
    }
    out
}

/// Get header for `.wtns` file.
/// ### Arguments:
/// `len: usize` - number of signals in witness vector;
/// `capacity: usize` - *optional* reserve memory for wtns (in bytes)
pub fn get_header(len: usize, capacity: usize, sections_num: u32) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(capacity);
    out.extend_from_slice(&[0; 64]);

    for i in 0..60 {
        out[i] = MAGIC_BYTES[i];
    }

    let sections_count = sections_num.to_le_bytes();
    for i in 8..12 {
        out[i] = sections_count[i - 8];
    }

    let wtns_count = (len as u64).to_le_bytes();
    for i in 0..4 {
        out[60 + i] = wtns_count[i];
    }

    out
}
