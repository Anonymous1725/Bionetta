use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    marker::PhantomData,
};
use serde::{ser::SerializeStruct, Serialize};
use serde::ser::Serializer;
use traits::{
    introspect::CircuitIntrospect,
    sym_tree_parser::{Groth16Indexes, PrecomputeError, UltraGrothIndexes},
};

use crate::lookup::lookup::Lookup;

#[macro_export]
/// Macro for declaring type instance of WtnsGenConfig;
/// ## Args
/// - `"Groth16" / "UltraGroth"` - proving backend
/// - `model: ty` - circuit architecture
/// - `wtns_size: usize`
/// ### UltraGroth specific (take them from snarkjs info)
/// - `constraints_num: usize`
/// - `labels_num: usize`
/// - `components_num: usize` - write whatever you want, this is probably redundant
/// - `public_size: usize`
/// - `chunks_total: usize`
/// - `lookup_size: usize`
macro_rules! WtnsGenConfig {
    ("Groth16", $MODEL: ty, $WTNS_SIZE: expr) => {
        witness_generator::generation::wtns_gen_config::WtnsGenConfig<
            $WTNS_SIZE,
            false,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            $MODEL
        >
    };
    ("UltraGroth", $MODEL: ty, $WTNS_SIZE: expr, $CONSTRAINTS_NUM: expr, $LABELS_NUM: expr, $COMPONENTS_NUM: expr, $PUBLIC_SIZE: expr, $CHUNKS_TOTAL: expr, $LOOKUP_SIZE: expr) => {
        witness_generator::generation::wtns_gen_config::WtnsGenConfig<
            { $WTNS_SIZE + $CHUNKS_TOTAL + 3 * $LOOKUP_SIZE },
            true,
            $WTNS_SIZE,
            { $CONSTRAINTS_NUM + $CHUNKS_TOTAL + 2 * $LOOKUP_SIZE },
            { $LABELS_NUM + $CHUNKS_TOTAL + 3 * $LOOKUP_SIZE },
            $COMPONENTS_NUM,
            $PUBLIC_SIZE,
            $CHUNKS_TOTAL,
            $LOOKUP_SIZE,
            $MODEL
        >
    };
}

pub struct UltraGrothIndexesJson<const PUBLIC_SIZE: usize> {
    pub first_round_wtns: Vec<u32>,
    pub second_round_wtns: Vec<u32>,
    pub rand_index: u32,
}

impl<const PUBLIC_SIZE: usize> Serialize for UltraGrothIndexesJson<PUBLIC_SIZE> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut st = serializer.serialize_struct("UltraGrothIndexes", 4)?;
        st.serialize_field("round1", &self.first_round_wtns)?;
        st.serialize_field("round2", &self.second_round_wtns)?;
        st.serialize_field(
            "public",
            &(1..=(PUBLIC_SIZE) as u32).collect::<Vec<u32>>(),
        )?;
        st.serialize_field("rand_index", &self.rand_index)?;
        st.end()
    }
}

impl<const PUBLIC_SIZE: usize> From<&UltraGrothIndexes> for UltraGrothIndexesJson<PUBLIC_SIZE> {
    fn from(idx: &UltraGrothIndexes) -> Self {
        Self {
            first_round_wtns: idx.first_round_wtns.clone(),
            second_round_wtns: idx.second_round_wtns.clone(),
            rand_index: idx.rand_index,
        }
    }
}

pub struct WtnsGenConfig<
    const WTNS_SIZE: usize,
    const ULTRA_GROTH: bool,
    const PL_WTNS_SIZE: usize, // pre lookup witness size
    const CONSTRAINTS_NUM: usize,
    const LABELS_NUM: usize,
    const COMPONENTS_NUM: usize,
    const PUBLIC_SIZE: usize,
    const CHUNKS_TOTAL: usize,
    const LOOKUP_SIZE: usize,
    T: CircuitIntrospect,
> {
    circuit: PhantomData<T>,
}

impl<
    const WTNS_SIZE: usize,
    const ULTRA_GROTH: bool,
    const PL_WTNS_SIZE: usize,
    const CONSTRAINTS_NUM: usize,
    const LABELS_NUM: usize,
    const COMPONENTS_NUM: usize,
    const PUBLIC_SIZE: usize,
    const CHUNKS_TOTAL: usize,
    const LOOKUP_SIZE: usize,
    T: CircuitIntrospect,
>
    WtnsGenConfig<
        WTNS_SIZE,
        ULTRA_GROTH,
        PL_WTNS_SIZE,
        CONSTRAINTS_NUM,
        LABELS_NUM,
        COMPONENTS_NUM,
        PUBLIC_SIZE,
        CHUNKS_TOTAL,
        LOOKUP_SIZE,
        T,
    >
{
    pub const WTNS_SIZE: usize = WTNS_SIZE;
    pub const ULTRA_GROTH: bool = ULTRA_GROTH;
    pub const PL_WTNS_SIZE: usize = PL_WTNS_SIZE;
    pub const CONSTRAINTS_NUM: usize = CONSTRAINTS_NUM;
    pub const LABELS_NUM: usize = LABELS_NUM;
    pub const COMPONENTS_NUM: usize = COMPONENTS_NUM;
    pub const PUBLIC_SIZE: usize = PUBLIC_SIZE;
    pub const CHUNKS_TOTAL: usize = CHUNKS_TOTAL;
    pub const LOOKUP_SIZE: usize = LOOKUP_SIZE;

    pub fn precompute(sym_path: &str, save_path: &str, zkey_indexes_path: Option<&str>) -> Result<(), PrecomputeError> {
        match ULTRA_GROTH {
            false => {
                let data = Groth16Indexes::precompute_groth_introspect::<T>(sym_path, WTNS_SIZE)?;
                let file = File::create(save_path)?;
                let mut writer = BufWriter::new(file);

                let encoded = bincode::encode_to_vec(&data, bincode::config::standard())?;
                writer.write_all(&encoded)?;
            }
            true => {
                let injected_path = format!("{}_injected.sym", sym_path.trim_end_matches(".sym"));
                Self::sym_inject(
                    sym_path,
                    &injected_path,
                    CHUNKS_TOTAL,
                    LOOKUP_SIZE,
                    PL_WTNS_SIZE,
                    LABELS_NUM - (CHUNKS_TOTAL + 3 * LOOKUP_SIZE),
                    COMPONENTS_NUM, 
                )?;

                let data = UltraGrothIndexes::precompute_ultra_groth::<
                    T,
                    Lookup<CHUNKS_TOTAL, LOOKUP_SIZE>,
                >(
                    &injected_path,
                    WTNS_SIZE,
                    PL_WTNS_SIZE + LOOKUP_SIZE, // signals from circom + frequencies
                    CHUNKS_TOTAL + 2 * LOOKUP_SIZE, // inv1 + inv2 + prod
                    CHUNKS_TOTAL,
                )?;
                let indexes_file = File::create(save_path)?;
                let mut indexes_writer = BufWriter::new(indexes_file);

                let encoded = bincode::encode_to_vec(&data, bincode::config::standard())?;
                indexes_writer.write_all(&encoded)?;

                if let Some(path) = zkey_indexes_path {
                    let zkey_indexes_json: UltraGrothIndexesJson<PUBLIC_SIZE> = UltraGrothIndexesJson::from(&data);

                    // serialize to JSON
                    let json_str = serde_json::to_string_pretty(&zkey_indexes_json).unwrap();

                    let mut file = File::create(path)?;
                    file.write_all(json_str.as_bytes())?;
                }
            }
        }
        Ok(())
    }

    pub fn insert_lookup(
        r1cs_path: &str,
        chunk_indexes: &[u32],
        rand_index: u32,
    ) -> Result<(), std::io::Error> {
        let injected_path = format!("{}_injected.r1cs", r1cs_path.trim_end_matches(".r1cs"));

        let injected_r1cs = File::create(injected_path)?;
        let mut writer = BufWriter::new(injected_r1cs);

        let constraint_bytes = Lookup::<CHUNKS_TOTAL, LOOKUP_SIZE>::inject_constraints(
            r1cs_path,
            chunk_indexes,
            PL_WTNS_SIZE as u32,
            rand_index,
            LABELS_NUM as u32,
        )?;

        writer.write_all(&constraint_bytes)?;
        Ok(())
    }

    fn sym_inject(
        sym_file: &str,
        out_path: &str,
        chunks_total: usize,
        lookup_size: usize,
        wtns_size: usize,
        signal_id: usize,
        component_id: usize,
    ) -> std::io::Result<()> {
        let file = std::fs::File::open(sym_file)?;
        let reader = BufReader::new(file);

        let mut lines: Vec<String> = reader.lines().collect::<Result<_, _>>()?;

        let mut signal_id_start = signal_id;
        let mut push_signals =
            |name: &str, signal_id_start: &mut usize, wtns_start: &mut usize, len: usize| {
                for i in 0..len {
                    lines.push(format!(
                        "{},{},{},{}[{}]",
                        *signal_id_start + i,
                        *wtns_start + i,
                        component_id,
                        name,
                        i
                    ));
                }
                *wtns_start += len;
                *signal_id_start += len;
            };

        let mut start = wtns_size;
        push_signals(
            &"main.frequencies",
            &mut signal_id_start,
            &mut start,
            lookup_size,
        );
        push_signals(&"main.inv1", &mut signal_id_start, &mut start, chunks_total);
        push_signals(&"main.inv2", &mut signal_id_start, &mut start, lookup_size);
        push_signals(&"main.prod", &mut signal_id_start, &mut start, lookup_size);

        let mut file = File::create(out_path)?;

        for line in lines {
            writeln!(file, "{}", line)?;
        }

        Ok(())
    }
}
