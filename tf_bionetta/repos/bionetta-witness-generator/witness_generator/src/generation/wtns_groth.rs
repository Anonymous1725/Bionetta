use std::os::raw::c_char;
use traits::{
    auxfunc::new_on_heap,
    domains::{Int256, Uint256},
    introspect::CircuitIntrospect,
    wtns_header::get_wtns_bytes,
    numeric::FieldUnsign,
    processing::Computable,
};

/// Generates full `.wtns` file bytes..
/// ## Arguments:
/// generic: `Model: Extractable + Computable`,
/// input: `Model::Input`,
/// push_indxs: `&[u32]`
pub fn generate_witness_groth<Model: CircuitIntrospect + Computable>(
    input: Model::Input,
    push_indxs: &[u32],
) -> Vec<u8> {
    let mut template = new_on_heap::<Model>();

    Model::process(input, &mut template);

    let mut values: Vec<Int256> = Vec::with_capacity(push_indxs.len());
    template.flatten_circuit(&mut values);

    drop(template);

    let witness_size: usize = push_indxs.len() + 1;
    let mut witness: Vec<Uint256> = vec![Uint256::ZERO; witness_size];
    witness[0] = Uint256::ONE;

    for i in 1..witness_size {
        let push_ind: u32 = push_indxs[i - 1];
        let val: Uint256 = values[push_ind as usize].to_field_unsign();
        witness[i] = val;
    }

    let wtns_bytes = get_wtns_bytes(witness);

    wtns_bytes
}
#[repr(C)]
pub struct WtnsBytes {
    pub data: *const u8,
    pub len: u64,
    pub error: *const c_char,
    pub error_len: u32,
}

pub unsafe extern "C" fn wtns_free(_self: *mut WtnsBytes) {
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
/// Macro for generating extern C function for `.wtns` bytes calculation.
/// ## Arguments
/// ```rust
/// $NAME: ident - // name for expanded function;
/// $MODEL: ty - // your's model type. it should implement Extractable, Computable traits for correct exection;
/// ```
/// ## Expands to
/// ```rust
/// #[unsafe(no_mangle)]
/// pub extern "C" fn $NAME(input_ptr: *const u8, input_len: usize) -> WtnsBytes
/// ```
/// ## INDEXES FROM PRECOMPUTE FILE SHOULD BE VISIBLE IN SCOPE
#[macro_export]
macro_rules! extern_c_wtns_gen_func {
    ($NAME: ident, $MODEL: ty, $SYM_INDEXES: expr) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn $NAME(input_ptr: *const u8, input_len: usize) -> WtnsBytes {
            let bytes = unsafe { std::slice::from_raw_parts(input_ptr, input_len) };
            let input = <$MODEL as Computable>::Input::from_json_bytes(bytes);

            match input {
                Ok(val) => {
                    let wtns = generate_witness_groth::<$MODEL>(val, &SYM_INDEXES.internal);

                    let len = wtns.len() as u64;
                    let ptr = Box::into_raw(wtns.into_boxed_slice()) as *const u8;
                    let error = std::ptr::null();
                    let error_len = 0;

                    WtnsBytes {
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

                    WtnsBytes {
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
