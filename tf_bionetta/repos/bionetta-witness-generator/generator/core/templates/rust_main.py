from pathlib import Path

from core.utils import(
    Consts,
    Groth16,
    UltraGroth,
    get_r1cs_info,
)


def init_main_precompute(sym_file: Path, rust_indexes: Path):
    if isinstance(Consts.PROVING_BACKEND, UltraGroth):
        return _init_ultragroth_precompute(sym_file, rust_indexes)
    elif isinstance(Consts.PROVING_BACKEND, Groth16):
        return _init_groth_precompute(sym_file, rust_indexes)
    raise ValueError(f"Unknown proving backend {Consts.PROVING_BACKEND}")


def _init_groth_precompute(sym_file: Path, rust_indexes: Path) -> str:
    r1cs_file = Path(str(sym_file).rsplit('.', 1)[0] + '.r1cs')
    info = get_r1cs_info(r1cs_file)
    
    return f'''#![recursion_limit = "512"]
#![allow(dead_code, non_upper_case_globals, non_snake_case)]
mod architecture;
mod weights;

use architecture::{Consts.CURR_NN}::{Consts.STRUCT_NAME};
use traits::sym_tree_parser::UltraGrothIndexes;
use witness_generator::WtnsGenConfig;

type CircuitInfo = WtnsGenConfig!(
    "Groth16",
    {Consts.STRUCT_NAME},
    {info.nWires}
);

fn main() {{
    CircuitInfo::precompute(
        "{sym_file}",
        "{rust_indexes}",
        None,
    ).unwrap_or_else(|e| {{
        eprintln!("Precompute failed: {{}}", e);
        std::process::exit(1);
    }});
}}'''


def _init_ultragroth_precompute(sym_file: Path, rust_indexes: Path) -> str:
    r1cs_file = Path(str(sym_file).rsplit('.', 1)[0] + '.r1cs')
    zkey_indexes = Path(str(sym_file).rsplit('.', 1)[0] + '_indexes.json')
    info = get_r1cs_info(r1cs_file)
    
    return f'''#![recursion_limit = "512"]
#![allow(dead_code, non_upper_case_globals, non_snake_case)]
mod architecture;
mod weights;

use architecture::{Consts.CURR_NN}::{Consts.STRUCT_NAME};
use traits::sym_tree_parser::UltraGrothIndexes;
use witness_generator::WtnsGenConfig;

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

fn main() {{
    CircuitInfo::precompute(
        "{sym_file}",
        "{rust_indexes}",
        Some("{zkey_indexes}"),
    ).unwrap_or_else(|e| {{
        eprintln!("Precompute failed: {{}}", e);
        std::process::exit(1);
    }});

    let bytes =
        std::fs::read("{rust_indexes}").expect("failed to read file");
    let data: UltraGrothIndexes = bincode::decode_from_slice(&bytes, bincode::config::standard())
        .expect("Decoding failed")
        .0;

    CircuitInfo::insert_lookup(
        "{r1cs_file}",
        &data.chunk_indexes,
        data.rand_index,
    ).unwrap_or_else(|e| {{
        eprintln!("R1CS injection is failed: {{}}", e);
        std::process::exit(1);
    }});
}}'''
