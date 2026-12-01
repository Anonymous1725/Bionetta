from pathlib import Path

from core.utils import(
    Consts,
    UltraGroth,
    Groth16,
    get_r1cs_info,
)


def generate_rust_lib(r1cs_file: Path, rust_indexes: Path):
    if isinstance(Consts.PROVING_BACKEND, UltraGroth):
        return _generate_ultragroth_rust_lib(r1cs_file, rust_indexes)
    elif isinstance(Consts.PROVING_BACKEND, Groth16):
        return _generate_groth16_rust_lib(r1cs_file, rust_indexes)
    raise ValueError(f"Unknown proving backend {Consts.PROVING_BACKEND}")


def _generate_groth16_rust_lib(r1cs_file: Path, rust_indexes: Path):
    info = get_r1cs_info(r1cs_file)
    test_input_file = Path(str(r1cs_file).rsplit('/', 2)[0] + '/test_input.json')
    input_struct = f"{Consts.STRUCT_NAME}Input"

    return f"""#![recursion_limit = "512"]
#![allow(dead_code, non_upper_case_globals, non_snake_case)]
mod architecture;
mod weights;

use std::{{
    fs::File,
    ffi::CString,
    io::{{BufWriter, Write}},
    sync::LazyLock,
}};
use traits::{{
    input_loader::ModelInput,
    processing::Computable,
    sym_tree_parser::Groth16Indexes,
}};
use witness_generator::{{
    WtnsGenConfig, extern_c_wtns_gen_func,
    generation::wtns_groth::{{generate_witness_groth, WtnsBytes}},
}};
use architecture::{Consts.CURR_NN}::{{{Consts.STRUCT_NAME}, {input_struct}}};

static SYM_INDEXES: LazyLock<Groth16Indexes> = LazyLock::new(|| {{
    let bytes =
        std::fs::read("{rust_indexes}").expect("failed to read file");
    let data: Groth16Indexes = bincode::decode_from_slice(&bytes, bincode::config::standard())
        .expect("failed to decode bincode")
        .0;
    data
}});

type CircuitInfo = WtnsGenConfig!(
    "Groth16",
    {Consts.STRUCT_NAME},
    {info.nWires}
);

extern_c_wtns_gen_func!(
    calc_wtns_{Consts.CURR_NN},
    {Consts.STRUCT_NAME},
    SYM_INDEXES
);

fn main() {{
    let input = {input_struct}::from_json("{test_input_file}").unwrap();
    let wtns = generate_witness_groth::<{Consts.STRUCT_NAME}>(
        input,
        &SYM_INDEXES.internal
    );

    let indexes_file = File::create("{Consts.CURR_NN}.wtns").unwrap();
    let mut indexes_writer = BufWriter::new(indexes_file);

    indexes_writer.write_all(&wtns).unwrap();   
}}
"""


def _generate_ultragroth_rust_lib(r1cs_file: Path, rust_indexes: Path) -> str:
    info = get_r1cs_info(r1cs_file)
    test_input_file = Path(str(r1cs_file).rsplit('/', 2)[0] + '/test_input.json')
    input_struct = f"{Consts.STRUCT_NAME}Input"

    return f"""#![recursion_limit = "512"]
#![allow(dead_code, non_upper_case_globals, non_snake_case)]
mod architecture;
mod weights;

use std::{{
    fs::File,
    ffi::CString,
    io::{{BufWriter, Write}},
    sync::LazyLock,
}};
use traits::{{
    input_loader::ModelInput,
    processing::Computable,
    sym_tree_parser::UltraGrothIndexes,
}};
use witness_generator::{{
    WtnsGenConfig, extern_c_wtns_lookup_func,
    generation::wtns_ug_new::{{UwtnsBytes, get_uwtns_bytes}},
}};
use architecture::{Consts.CURR_NN}::{{{Consts.STRUCT_NAME}, {input_struct}}};

static SYM_INDEXES: LazyLock<UltraGrothIndexes> = LazyLock::new(|| {{
    let bytes =
        std::fs::read("{rust_indexes}").expect("failed to read file");
    let data: UltraGrothIndexes = bincode::decode_from_slice(&bytes, bincode::config::standard())
        .expect("failed to decode bincode")
        .0;
    data
}});

type CircuitInfo = WtnsGenConfig!(
    "UltraGroth",
    {Consts.STRUCT_NAME},
    {info.nWires},
    {info.mConstraints},
    {info.nLabels},
    1, // Plug
    {info.nPubIn + info.nPubOut},
    {Consts.CHUNKS_TOTAL},
    {Consts.LOOKUP_SIZE}
);

extern_c_wtns_lookup_func!(
    calc_uwtns_{Consts.CURR_NN},
    {Consts.STRUCT_NAME},
    CircuitInfo,
    SYM_INDEXES
);

fn main() {{
    let input = {input_struct}::from_json("{test_input_file}").unwrap();
    let uwtns = get_uwtns_bytes::<{Consts.STRUCT_NAME}>(
        input,
        CircuitInfo::WTNS_SIZE as u32,
        CircuitInfo::LOOKUP_SIZE,
        &SYM_INDEXES
    );

    let indexes_file = File::create("{Consts.CURR_NN}.uwtns").unwrap();
    let mut indexes_writer = BufWriter::new(indexes_file);

    indexes_writer.write_all(&uwtns).unwrap();   
}}
"""
