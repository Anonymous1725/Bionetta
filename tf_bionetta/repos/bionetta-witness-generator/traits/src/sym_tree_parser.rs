use crate::introspect::{CircuitIntrospect, CircuitNode, CircuitTraverseError};
use bincode::{Decode, Encode};
use std::{
    fs,
    io::{self, BufRead},
    sync::{Arc, Mutex}
};

pub enum VarIndexesMap {
    UltraGrothIndexes(UltraGrothIndexes),
    Groth16Indexes(Groth16Indexes),
}

#[derive(Encode, Decode)]
pub struct UltraGrothIndexes {
    pub first_round_wtns: Vec<u32>,
    pub second_round_wtns: Vec<u32>,
    pub first_round_internal: Vec<u32>,
    pub second_round_internal: Vec<u32>,
    pub chunk_indexes: Vec<u32>,
    pub rand_index: u32,
    pub frst_internal_size: usize,
    pub scnd_internal_size: usize,
}

#[derive(Encode, Decode)]
pub struct Groth16Indexes {
    pub internal: Vec<u32>,
}

pub enum PrecomputeError {
    IOError(std::io::Error),
    CircuitTraverseError(CircuitTraverseError),
    EncodeError(bincode::error::EncodeError),
}

impl std::fmt::Display for PrecomputeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CircuitTraverseError(err) => {
                write!(f, "{}", err.to_string())
            }
            Self::EncodeError(err) => {
                write!(f, "{}", err.to_string())
            }
            Self::IOError(err) => {
                write!(f, "{}", err.to_string())
            }
        }
    }
}

impl From<std::io::Error> for PrecomputeError {
    fn from(value: std::io::Error) -> Self {
        Self::IOError(value)
    }
}

impl From<CircuitTraverseError> for PrecomputeError {
    fn from(value: CircuitTraverseError) -> Self {
        Self::CircuitTraverseError(value)
    }
}

impl From<bincode::error::EncodeError> for PrecomputeError {
    fn from(value: bincode::error::EncodeError) -> Self {
        Self::EncodeError(value)
    }
}

impl Groth16Indexes {
    fn parse_sym_file(sym_file: &str, wtns_size: usize) -> io::Result<Vec<String>> {
        let file = fs::File::open(sym_file)?;
        let reader = io::BufReader::new(file);

        let mut indices = Vec::with_capacity(wtns_size + 2);

        for line in reader.lines() {
            let line = line?;
            let parts: Vec<&str> = line.split(",").collect();
            let wtns_ind = parts[1];
            let path = parts[3];
            if wtns_ind != "-1" {
                indices.push(path.to_string());
            }
        }

        Ok(indices)
    }

    fn extract_indexes_introspect(
        sym_file: &str,
        root_node: CircuitNode,
        wtns_size: usize,
    ) -> Result<Vec<u32>, PrecomputeError> {
        let signals = Self::parse_sym_file(sym_file, wtns_size)?;

        let mut res: Vec<u32> = Vec::with_capacity(wtns_size);

        for signal in signals {
            res.push((root_node.get_index(&signal)?) as u32)
        }

        Ok(res)
    }

    pub fn precompute_groth_introspect<T: CircuitIntrospect>(
        sym_path: &str,
        witness_size: usize,
    ) -> Result<Self, PrecomputeError> {
        let mut root = CircuitNode::component(1, 0);
        T::introspect("main", &mut root);
        root.enumerate(&mut 0);

        let indexes: Vec<u32> = Self::extract_indexes_introspect(sym_path, root, witness_size)?;

        Ok(Self { internal: indexes })
    }
}

impl UltraGrothIndexes {
    const LOOKUP_KEYWORDS: [&'static str; 1] = ["l00k4p"];
    const RAND_KEYWORD: &'static str = "main.rand";

    fn parse_sym_file(
        sym_file: &str,
        wtns_size: usize,
        chunks_total: usize,
    ) -> io::Result<(Vec<String>, Vec<u32>, u32)> {
        let file = fs::File::open(sym_file)?;
        let reader = io::BufReader::new(file);

        let mut indices = Vec::with_capacity(wtns_size + 2);
        let mut lookup_indexes = Vec::with_capacity(chunks_total);
        let mut rand = 0;

        let lookup_check = |path: &str| -> bool {
            let mut res = false;
            Self::LOOKUP_KEYWORDS
                .iter()
                .for_each(|keyword| res |= path.contains(keyword));
            res
        };

        for line in reader.lines() {
            let line = line?;
            let parts: Vec<&str> = line.split(",").collect();
            let wtns_ind = parts[1];
            let signal_full_name = parts[3];
            if wtns_ind == "-1" {
                continue;
            }
            indices.push(signal_full_name.to_string());

            if lookup_check(signal_full_name) {
                lookup_indexes.push(u32::from_str_radix(wtns_ind, 10).unwrap());
            }

            if signal_full_name == Self::RAND_KEYWORD {
                rand = u32::from_str_radix(wtns_ind, 10).unwrap();
            }
        }

        Ok((indices, lookup_indexes, rand))
    }

    fn extract_indexes_introspect(
        sym_file: &str,
        root_node: CircuitNode,
        wtns_size: usize,
        chunks_total: usize,
    ) -> Result<(Vec<u32>, Vec<u32>, u32), PrecomputeError> {
        let signals = Self::parse_sym_file(sym_file, wtns_size, chunks_total)?;

        // let mut res: Vec<u32> = Vec::with_capacity(wtns_size);
        // 
        // for signal in signals.0 {
        //     let index = root_node.get_index(&signal)?;
        //     res.push(index as u32); 
        // }

        assert!(signals.0.len() + 1 == wtns_size);

        let signals_arc = Arc::new(signals.0);
        let root_arc = Arc::new(root_node);
        let res = extract_indexes_introspect(signals_arc, root_arc)?;

        Ok((res, signals.1, signals.2))
    }

    pub fn precompute_ultra_groth<T: CircuitIntrospect, U: CircuitIntrospect>(
        sym_path: &str,
        wtns_size: usize,
        wtns_size_frst_round: usize,
        wtns_size_scnd_round: usize,
        chunks_total: usize,
    ) -> Result<UltraGrothIndexes, PrecomputeError> {
        let first_round_size = T::signals_count();
        let second_round_size = U::signals_count();

        let mut root = CircuitNode::component(1, first_round_size + second_round_size);
        let mut round1 = CircuitNode::component(1, 0);
        let mut round2 = CircuitNode::component(1, 0);

        T::introspect("round1", &mut round1);
        U::introspect("round2", &mut round2);

        root.insert_leaf(
            "main",
            CircuitNode::component(
                T::LEAFS_COUNT + U::LEAFS_COUNT,
                first_round_size + second_round_size,
            ),
        );

        let main_node = root.get_mut_component("main").unwrap();
        let node_round1 = *round1.take_leaf("round1").unwrap();
        let node_round2 = *round2.take_leaf("round2").unwrap();

        main_node.consume(node_round1);
        main_node.consume(node_round2);

        main_node.enumerate(&mut 0);

        // For debug output
        // let mut file = File::create("node_tree_debug_info.txt")?;
        // file.write_all(format!("{:#?}", main_node.display()).replace("\\n", "\n").as_bytes())?;

        // Indexes in witness vector corresponding to first/second round
        let mut wtns_ind_frst: Vec<u32> = Vec::with_capacity(wtns_size_frst_round);
        let mut wtns_ind_scnd: Vec<u32> = Vec::with_capacity(wtns_size_scnd_round);

        // Indexes in push vector corresponding to first/second round.
        // Push vector is vector of all values computed during template execution.
        // We extract only those that belong to witness.
        let mut push_ind_frst: Vec<u32> = Vec::with_capacity(first_round_size);
        let mut push_ind_scnd: Vec<u32> = Vec::with_capacity(second_round_size);

        let sym_info = Self::extract_indexes_introspect(sym_path, root, wtns_size, chunks_total)?;
        let indexes = sym_info.0;
        let chunk_indexes = sym_info.1;

        for i in 1..wtns_size {
            let vec_index: usize = indexes[i - 1] as usize;
            if vec_index < first_round_size as usize {
                wtns_ind_frst.push(i as u32);
                push_ind_frst.push(vec_index as u32);
            } else {
                // We subtract frst_round_size because push vector will be calculated separately during second round
                wtns_ind_scnd.push(i as u32);
                push_ind_scnd.push(vec_index as u32 - first_round_size as u32);
            }
        }

        let res = UltraGrothIndexes {
            first_round_wtns: wtns_ind_frst,
            second_round_wtns: wtns_ind_scnd,
            first_round_internal: push_ind_frst,
            second_round_internal: push_ind_scnd,
            chunk_indexes,
            rand_index: sym_info.2,
            frst_internal_size: first_round_size,
            scnd_internal_size: second_round_size,
        };

        Ok(res)
    }
}

const WORKERS_COUNT: usize = 4;

fn extract_indexes_introspect(
    signals: Arc<Vec<String>>,
    root_node: Arc<CircuitNode>,
) -> Result<Vec<u32>, PrecomputeError> {

    let workers = threadpool::ThreadPool::new(WORKERS_COUNT);
    
    let wtns_size = signals.len();
    let res = Arc::new(Mutex::new(vec![0 as u32; wtns_size]));

    let area_size = wtns_size / WORKERS_COUNT;

    for i in 0..WORKERS_COUNT {
        let signals_arc = Arc::clone(&signals);
        let root_arc = Arc::clone(&root_node);
        let res_arc = Arc::clone(&res);

        workers.execute(move || {
            for j in 0..area_size {
                let expr = &signals_arc[i * area_size + j];
                let index = root_arc.get_index (expr).unwrap();
                res_arc.lock().unwrap()[i * area_size + j] = index as u32;         
            }
        });
    }
    workers.join();

    {
        let signals_arc = Arc::clone(&signals);
        let root_arc = Arc::clone(&root_node);
        let res_arc = Arc::clone(&res);

        for j in (WORKERS_COUNT * area_size)..wtns_size {
            let expr = &signals_arc[j];
            let index = root_arc.get_index (expr).unwrap();
            res_arc.lock().unwrap()[j] = index as u32;         
        }
    }

    let data = Arc::into_inner(res).unwrap().into_inner().unwrap();
    Ok(data)
}
