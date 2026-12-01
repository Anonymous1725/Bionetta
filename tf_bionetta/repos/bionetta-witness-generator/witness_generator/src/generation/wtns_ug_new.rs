use std::{os::raw::c_char, ptr};

use traits::{
    auxfunc::new_on_heap,
    domains::{Int256, Uint256},
    introspect::CircuitIntrospect,
    numeric::FieldUnsign,
    processing::{Computable, Lookupable},
    sym_tree_parser::UltraGrothIndexes,
};

use crate::lookup::lookup::{Lookup, LookupInput};

const MAGIC_BYTES: [u8; 60] = [
    0x77, 0x74, 0x6E, 0x73, 0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x28, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0xF0,
    0x93, 0xF5, 0xE1, 0x43, 0x91, 0x70, 0xB9, 0x79, 0x48, 0xE8, 0x33, 0x28, 0x5D, 0x58, 0x81, 0x81,
    0xB6, 0x45, 0x50, 0xB8, 0x29, 0xA0, 0x31, 0xE1, 0x72, 0x4E, 0x64, 0x30,
];

fn get_header(len: usize, capacity: usize, sections_num: u32) -> Vec<u8> {
    let mut out: Vec<u8> = vec![0; capacity];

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

/// Writes given slice as section to wtns vector. Uses direct memory copying underhood, so pay attention to aligment / vector size.
fn write_section<T>(section_num: u32, slice: &[T], ind: &mut usize, vec: &mut Vec<u8>) {
    let section_bytes = section_num.to_le_bytes();
    let len = slice.len() * size_of::<T>();
    let len_bytes = (len as u64).to_le_bytes();

    for i in 0..4 {
        vec[*ind + i] = section_bytes[i];
    }
    *ind += 4;

    for i in 0..8 {
        vec[*ind + i] = len_bytes[i];
    }
    *ind += 8;

    unsafe {
        ptr::copy_nonoverlapping(
            slice.as_ptr() as *const u8,
            vec.as_mut_ptr().add(*ind) as *mut u8,
            len as usize,
        );
    }
    *ind += len;
}

/// Executes model for given input and pushes all values (in order of field declaration) to vector. Field elements represented as `4` `u64`.
pub fn execute_round<Model: CircuitIntrospect + Computable>(
    input: Model::Input,
    wtns_digits: &mut [u64],
    wtns_indxs: &[u32],
    push_indxs: &[u32],
    pushed_count: usize,
) -> Box<Model> {
    let mut model = new_on_heap::<Model>();

    Model::process(input, &mut model);
    // plus one just to be sure
    let mut pushed_value: Vec<Int256> = Vec::with_capacity(pushed_count + 1);
    model.flatten_circuit(&mut pushed_value);

    let round_length: usize = wtns_indxs.len();

    for i in 0..round_length {
        let wtns_ind: u32 = wtns_indxs[i];
        let push_ind: u32 = push_indxs[i];

        let casted: Uint256 = pushed_value[push_ind as usize].to_field_unsign();
        let digits: &[u64; 4] = casted.digits();

        let digit_ind: usize = (wtns_ind as usize) << 2;
        wtns_digits[digit_ind + 0] = digits[0];
        wtns_digits[digit_ind + 1] = digits[1];
        wtns_digits[digit_ind + 2] = digits[2];
        wtns_digits[digit_ind + 3] = digits[3];
    }

    model
}

/// Function to debug lookup witness. Inserts toy randomness to fill lookup-related signals.
/// Write resulting `Vec<u8>` to `.wtns` file and run
/// ```bash
/// snarkjs wtns check *.r1cs *.wtns
/// ```
/// to check correctness
pub fn get_wtns_ug_debug<
    const CHUNKS_TOTAL: usize,
    const LOOKUP_SIZE: usize,
    Model: Computable + CircuitIntrospect + Lookupable,
>(
    input: Model::Input,
    wtns_size: u32,
    index_map: &UltraGrothIndexes,
) -> Vec<u8> {
    let mut wtns_digits: Vec<u64> = vec![0u64; (wtns_size as usize) << 2];
    wtns_digits[0] = 1;

    let round1 = execute_round::<Model>(
        input,
        &mut wtns_digits,
        &index_map.first_round_wtns,
        &index_map.first_round_internal,
        index_map.frst_internal_size,
    );

    let mut chunks = Vec::with_capacity(CHUNKS_TOTAL);
    index_map.chunk_indexes.iter().for_each(|i| {
        let chunk = wtns_digits[(*i << 2) as usize];
        chunks.push(chunk as u32);
    });

    let mut frequencies = vec![0 as u32; LOOKUP_SIZE];
    round1.update_frequencies(&mut frequencies);

    let lookup_input = LookupInput::new(Int256::from(123), chunks, frequencies);

    execute_round::<Lookup<CHUNKS_TOTAL, LOOKUP_SIZE>>(
        lookup_input,
        &mut wtns_digits,
        &index_map.second_round_wtns,
        &index_map.second_round_internal,
        index_map.scnd_internal_size,
    );

    let capacity = 64 + (12 + wtns_digits.len() * size_of::<u64>());

    let mut header = get_header(wtns_size as usize, capacity, 2);
    let mut ind = 64;

    // Signals section
    write_section::<u64>(2, &wtns_digits, &mut ind, &mut header);

    header
}

/// Calculates signals for first round of lookup protocol and writes bytes of `.uwtns` file.
/// ## `.uwtns` structure:
/// `section_type` - 4 bytes, `section_size` - 8 bytes (numbers in little endian)
/// - header: name, version, section numeral, number of sections, witness vector size. `section_type - 0x01 00 00 00`, `section_size`
/// - signals: entire witness vector (zeros on signals which belong to second round). `section_type = 0x02 00 00 00`, `section_size`
/// - chunks: chunks from parts of circuit which use lookups. `section_type = 0x03 00 00 00`, `section_size`
/// - frequencies: table of `LOOKUP_SIZE` with frequencies of each extracted chunk. `section_type = 0x04 00 00 00`, `section_size`
/// - wtns_indxs2. see description below `section_type = 0x05 00 00 00`, `section_size`
/// - push_indxs2. see description below `section_type = 0x06 00 00 00`, `section_size`
/// ## Argumetns:
/// ### Generic:
/// ```rust
/// Model: Computable + Extractable + Lookupable
/// ```
/// ### Ordinary:
/// ```rust
/// input: Model::Input - //inputs wrapped in internal alias;
/// wtns_size: u32 - // number of signals in witness vector;
/// wtns_ind1: &[u32] - // index in witness vector of signal located on push_ind[i] for first round;
/// wtns_ind2: &[u32] - // index in witness vector of signal located on push_ind[i] for second round;
/// push_ind1: &[u32] - // indexes of signals in internal representation which belong to first round;
/// push_ind2: &[u32] - // indexes of signals in internal representation which belong to second round;
/// ```
pub fn get_uwtns_bytes<Model: Computable + CircuitIntrospect + Lookupable>(
    input: Model::Input,
    wtns_size: u32,
    lookup_size: usize,
    index_map: &UltraGrothIndexes,
) -> Vec<u8> {
    let mut wtns_digits: Vec<u64> = vec![0u64; (wtns_size as usize) << 2];
    wtns_digits[0] = 1;

    let template = execute_round::<Model>(
        input,
        &mut wtns_digits,
        &index_map.first_round_wtns,
        &index_map.first_round_internal,
        index_map.frst_internal_size,
    );

    let mut chunks = Vec::with_capacity(index_map.chunk_indexes.len());

    index_map.chunk_indexes.iter().for_each(|i| {
        let chunk = wtns_digits[(i << 2) as usize];
        chunks.push(chunk as u32);
    });

    let mut frequencies = vec![0 as u32; lookup_size];
    template.update_frequencies(&mut frequencies);

    // Total size = header (64 bytes) + for each section: 4 bytes for section numeral, 8 bytes for section size in bytes, section data
    let capacity = 64
        + (12 + wtns_digits.len() * size_of::<u64>())
        + (12 + chunks.len() * size_of::<u32>())
        + (12 + frequencies.len() * size_of::<u32>())
        + (12 + index_map.second_round_wtns.len() * size_of::<u32>())
        + (12 + index_map.second_round_internal.len() * size_of::<u32>());

    let mut header = get_header(wtns_size as usize, capacity, 6);
    let mut ind = 64;

    // Signals section
    write_section::<u64>(2, &wtns_digits, &mut ind, &mut header);

    // Chunks section
    write_section::<u32>(3, &chunks, &mut ind, &mut header);

    // Frequencies section
    write_section::<u32>(4, &frequencies, &mut ind, &mut header);

    // Wtns indexes section
    write_section::<u32>(5, &index_map.second_round_wtns, &mut ind, &mut header);

    // Push indexes section
    write_section::<u32>(6, &index_map.second_round_internal, &mut ind, &mut header);

    header
}

#[repr(C)]
pub struct UwtnsBytes {
    pub data: *const u8,
    pub len: u64,
    pub error: *const c_char,
    pub error_len: u32,
}

pub unsafe extern "C" fn uwtns_free(_self: *mut UwtnsBytes) {
    let mut wtns = unsafe { _self.read() };

    if !wtns.data.is_null() {
        drop(unsafe { Box::from_raw(wtns.data as *mut u8) });
        wtns.data = std::ptr::null();
    }

    if !wtns.error.is_null() {
        drop(unsafe { Box::from_raw(wtns.error as *mut c_char) });
        wtns.error = std::ptr::null();
    }
}

/// Macro for generating extern C function for `.uwtns` bytes calculation.
/// ## Arguments
/// ```rust
/// $NAME: ident - // name for expanded function;
/// $MODEL: ty - // your's model type. it should implement Extractable, Computable and Lookupable traits for correct exection;
/// $INDEXES: UltraGrothIndexes
/// ```
/// ## Expands to
/// ```rust
/// #[unsafe(no_mangle)]
/// pub extern "C" fn $NAME(input_ptr: *const u8, input_len: usize) -> UwtnsBytes
/// ```
/// ## INDEXES FROM PRECOMPUTE FILE SHOULD BE VISIBLE IN SCOPE
#[macro_export]
macro_rules! extern_c_wtns_lookup_func {
    ($NAME: ident, $MODEL: ty, $WTNS_CONFIG: ty, $INDEXES: expr) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn $NAME(input_ptr: *const u8, input_len: usize) -> UwtnsBytes {
            let bytes = unsafe { std::slice::from_raw_parts(input_ptr, input_len) };
            let input = <$MODEL as Computable>::Input::from_json_bytes(bytes);

            match input {
                Ok(val) => {
                    let wtns = get_uwtns_bytes::<$MODEL>(
                        val,
                        <$WTNS_CONFIG>::WTNS_SIZE as u32,
                        <$WTNS_CONFIG>::LOOKUP_SIZE,
                        &$INDEXES,
                    );

                    let len = wtns.len() as u64;
                    let ptr = Box::into_raw(wtns.into_boxed_slice()) as *const u8;
                    let error = std::ptr::null();
                    let error_len = 0;

                    UwtnsBytes {
                        data: ptr,
                        len,
                        error,
                        error_len,
                    }
                }
                Err(e) => {
                    let s = CString::new(e.to_string()).unwrap();

                    let error_len = s.count_bytes() as u32;
                    let error = s.into_raw();
                    let ptr = std::ptr::null();
                    let len = 0;

                    UwtnsBytes {
                        data: ptr,
                        len,
                        error,
                        error_len,
                    }
                }
            }
        }
    };
}
