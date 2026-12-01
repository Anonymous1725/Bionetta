use macro_utils::CircuitIntrospect;
use traits::{
    auxfunc::{field_mult, mod_inverse},
    domains::{Int256, Uint256},
    introspect::CircuitNode,
    numeric::BN128_MINUS_ONE_UNSG,
    processing::Computable,
    shaped_array::Array,
};

/*
    This file implements logic for manual injection of lookup constraints.

    Workflow:

    1. A plain Circom circuit with lookup activations is compiled.

    2. Using `src::generation::lookup_injector`, we parse the `.sym` file:
       - Regular symbols are parsed.
       - Additional parsing extracts "chunk signals".

    3. Based on the lookup table size and the number of chunks, the following
       signals are appended to the `.sym` file:
       - frequencies[] : LOOKUP_SIZE
       - inv1[]        : CHUNKS_TOTAL
       - inv2[]        : LOOKUP_SIZE
       - prod[]        : LOOKUP_SIZE

    4. Using chunk indexes from the original `.sym` file, we build new R1CS
       constraints via the Lookup template. The following constraints are injected
       into the `.r1cs` file:
       - (rand + chunk[i]) * inv1[i] === 1
       - (rand + i) * inv2[i] === 1
       - (-inv2[i]) * frequency[i] - (-prod[i]) == 0

    5. With the modified `.r1cs` and `.sym` artifacts, you can generate the
       `.uwtns` file using the `gen_uwtns_bytes()` function.
*/

pub struct LookupInput {
    pub rand: Int256,
    pub chunks: Vec<u32>,
    pub frequencies: Vec<u32>,
}

impl LookupInput {
    pub fn new(rand: Int256, chunks: Vec<u32>, frequencies: Vec<u32>) -> Self {
        LookupInput {
            rand,
            chunks,
            frequencies,
        }
    }
}

fn to_le_bytes_u256(inp: Uint256) -> [u8; 32] {
    let mut res = [0 as u8; 32];
    let bytes = inp.to_radix_le(256);
    let len = bytes.len();
    res[0..len].copy_from_slice(&bytes);
    res
}
#[derive(CircuitIntrospect)]
pub struct Lookup<const CHUNKS_TOTAL: usize, const LOOKUP_SIZE: usize> {
    pub rand: Int256,
    pub inv1: Array<CHUNKS_TOTAL, Int256>,
    pub inv2: Array<LOOKUP_SIZE, Int256>,
    pub prod: Array<LOOKUP_SIZE, Int256>,
}

fn write_over(array: &mut [u8], val: &[u8], ind: &mut usize) {
    let target = &mut array[*ind..(*ind + val.len())];
    target.copy_from_slice(val);
    *ind += val.len();
}

fn read_u32(array: &[u8], ind: &mut usize) -> u32 {
    let mut buffer = [0 as u8; 4];
    buffer.copy_from_slice(&array[*ind..(*ind + 4)]);
    *ind += 4;
    u32::from_le_bytes(buffer)
}

fn read_u64(array: &[u8], ind: &mut usize) -> u64 {
    let mut buffer = [0 as u8; 8];
    buffer.copy_from_slice(&array[*ind..(*ind + 8)]);
    *ind += 8;
    u64::from_le_bytes(buffer)
}

impl<const CHUNKS_TOTAL: usize, const LOOKUP_SIZE: usize> Lookup<CHUNKS_TOTAL, LOOKUP_SIZE> {
    // returns le bytes of constraints (rand + chunk[i]) * inv1[i] === 1
    fn inv1_constraints(chunk_indexes: &[u32], rand_index: u32, inv1_index: u32) -> Vec<u8> {
        // closure for writing single constraint of such type
        let constr = |rand_index: u32, chunk_index: u32, inv1_index: u32| -> [u8; 156] {
            let mut res = [0 as u8; 156];
            let mut i = 0;

            let mut advance = |val: &[u8]| {
                write_over(&mut res, val, &mut i);
            };

            // LHS
            // num of non zero wires
            // wire id + it's value
            advance(&(2 as u32).to_le_bytes());
            advance(&rand_index.to_le_bytes());
            advance(&to_le_bytes_u256(Uint256::ONE));
            // wire id + it's value
            advance(&chunk_index.to_le_bytes());
            advance(&to_le_bytes_u256(Uint256::ONE));

            // RHS
            // num of non zero wires
            advance(&(1 as u32).to_le_bytes());
            // wire id + it's value
            advance(&inv1_index.to_le_bytes());
            advance(&to_le_bytes_u256(Uint256::ONE));

            // EHS
            // num of non zero wires
            advance(&(1 as u32).to_le_bytes());
            // wire id + it's value
            advance(&(0 as u32).to_le_bytes());
            advance(&to_le_bytes_u256(Uint256::ONE));

            res
        };

        let mut res = Vec::with_capacity(CHUNKS_TOTAL * 156);

        for i in 0..CHUNKS_TOTAL {
            res.extend(constr(rand_index, chunk_indexes[i], inv1_index + i as u32));
        }

        res
    }

    // returns le bytes of constraints (rand + i) * inv2[i] === 1
    fn inv2_constraints(rand_index: u32, inv2_index: u32) -> Vec<u8> {
        // closure for writing single constraint of such type
        let constr = |rand_index: u32, index: u32, inv2_index: u32| -> [u8; 156] {
            let mut res = [0 as u8; 156];
            let mut i = 0;

            let mut advance = |val: &[u8]| {
                write_over(&mut res, val, &mut i);
            };

            // LHS
            // num of non zero wires
            advance(&(2 as u32).to_le_bytes());
            // wire id + it's value
            advance(&(0 as u32).to_le_bytes());
            advance(&to_le_bytes_u256(Uint256::from(index)));
            // wire id + it's value
            advance(&rand_index.to_le_bytes());
            advance(&to_le_bytes_u256(Uint256::ONE));

            // RHS
            // num of non zero wires
            advance(&(1 as u32).to_le_bytes());
            // wire id + it's value
            advance(&inv2_index.to_le_bytes());
            advance(&to_le_bytes_u256(Uint256::ONE));

            // EHS
            // num of non zero wires
            advance(&(1 as u32).to_le_bytes());
            // wire id + it's value
            advance(&(0 as u32).to_le_bytes());
            advance(&to_le_bytes_u256(Uint256::ONE));

            res
        };

        let mut res = Vec::with_capacity(LOOKUP_SIZE * 156);

        for i in 0..LOOKUP_SIZE {
            res.extend(constr(rand_index, i as u32, inv2_index + i as u32));
        }

        res
    }

    // return le bytes of constraints (-inv2[i]) * frequency[i] - (-prod[i]) == 0
    fn frequency_constraint(inv2_index: u32, frequency_index: u32, prod_index: u32) -> Vec<u8> {
        let constr = |inv2_index: u32, frequency_index: u32, prod_index: u32| -> [u8; 120] {
            let mut res = [0 as u8; 120];
            let mut i = 0;

            let mut advance = |val: &[u8]| {
                write_over(&mut res, val, &mut i);
            };

            // LHS
            // num of non zero wires
            advance(&(1 as u32).to_le_bytes());
            // wire id + it's value
            advance(&(inv2_index as u32).to_le_bytes());
            advance(&to_le_bytes_u256(BN128_MINUS_ONE_UNSG));

            // RHS
            // num of non zero wires
            advance(&(1 as u32).to_le_bytes());
            // wire id + it's value
            advance(&frequency_index.to_le_bytes());
            advance(&to_le_bytes_u256(Uint256::ONE));

            // EHS
            // num of non zero wires
            advance(&(1 as u32).to_le_bytes());
            // wire id + it's value
            advance(&(prod_index).to_le_bytes());
            advance(&to_le_bytes_u256(BN128_MINUS_ONE_UNSG));

            res
        };

        let mut res = Vec::with_capacity(LOOKUP_SIZE * 120);

        for i in 0..LOOKUP_SIZE {
            res.extend(constr(
                inv2_index + i as u32,
                frequency_index + i as u32,
                prod_index + i as u32,
            ));
        }

        res
    }

    fn lookup_constraints(chunk_indexes: &[u32], frequency_start: u32, rand_index: u32) -> Vec<u8> {
        let mut res =
            Vec::with_capacity(156 * CHUNKS_TOTAL + 120 * LOOKUP_SIZE + 156 * LOOKUP_SIZE);

        let inv1_start = frequency_start + LOOKUP_SIZE as u32;
        let inv2_start = inv1_start + CHUNKS_TOTAL as u32;
        let prod_start = inv2_start + LOOKUP_SIZE as u32;

        res.extend(Self::inv1_constraints(
            chunk_indexes,
            rand_index,
            inv1_start,
        ));
        res.extend(Self::inv2_constraints(rand_index, inv2_start));
        res.extend(Self::frequency_constraint(
            inv2_start,
            frequency_start,
            prod_start,
        ));

        res
    }

    /// Returns bytes of R1CS Bionetta model with injected lookup constraints.
    /// ## Args
    /// - `r1cs_path: &str` - path to original .r1cs file
    /// - `chunk_indexes: &[u32]` - indexes of chunk signals in original witness vector
    /// - `frequency_start: u32` - length of original witness vector
    /// - `signal_id: u32` - greates signal id from original witness vector
    pub fn inject_constraints(
        r1cs_path: &str,
        chunk_indexes: &[u32],
        wtns_size_old: u32,
        rand_index: u32,
        signal_id: u32,
    ) -> Result<Vec<u8>, std::io::Error> {
        let new_constraints = Self::lookup_constraints(chunk_indexes, wtns_size_old, rand_index);
        let new_wires_num = 3 * LOOKUP_SIZE + CHUNKS_TOTAL;
        let new_constraints_num = 2 * LOOKUP_SIZE + CHUNKS_TOTAL;
        let new_labels_num = new_wires_num;

        let mut bytes = std::fs::read(r1cs_path)?;
        // TODO: better approx for res size
        let mut res = Vec::with_capacity(
            bytes.len()
                + 156 * CHUNKS_TOTAL
                + 120 * LOOKUP_SIZE
                + 156 * LOOKUP_SIZE
                + 32 * new_wires_num
                + 8 * new_labels_num,
        );

        let find_section = |ty: u32, start: usize| -> usize {
            let mut found = false;
            let mut ind = start;
            let mut size = 0;

            while !found {
                ind += size as usize;
                let section_type = read_u32(&bytes, &mut ind);
                size = read_u64(&bytes, &mut ind);
                found = section_type == ty;
            }

            ind - 12
        };

        let header_origin = find_section(1, 12);
        let constraints_origin = find_section(2, 12);
        let labels_origin = find_section(3, 12);

        let mut header_iter = header_origin + 4;
        let mut constraints_iter = constraints_origin + 4;
        let mut labels_iter = labels_origin + 4;

        // HEADER
        let header_size_orig = read_u64(&bytes, &mut header_iter);
        let field_size = read_u32(&bytes, &mut header_iter);

        header_iter += field_size as usize;

        let wires_num = read_u32(&bytes, &mut header_iter);
        write_over(
            &mut bytes,
            &(wires_num + new_wires_num as u32).to_le_bytes(),
            &mut (header_iter - 4),
        );

        header_iter += 12;

        let labels_num = read_u64(&bytes, &mut header_iter);
        write_over(
            &mut bytes,
            &(labels_num + new_labels_num as u64).to_le_bytes(),
            &mut (header_iter - 8),
        );

        let constraints_num = read_u32(&bytes, &mut header_iter);
        write_over(
            &mut bytes,
            &(constraints_num + new_constraints_num as u32).to_le_bytes(),
            &mut (header_iter - 4),
        );

        // CONSTRAINTS
        let constraints_size_orig = read_u64(&bytes, &mut constraints_iter);
        write_over(
            &mut bytes,
            &(constraints_size_orig + new_constraints.len() as u64).to_le_bytes(),
            &mut (constraints_iter - 8),
        );

        // LABELS
        let labels_size_orig = read_u64(&bytes, &mut labels_iter);
        write_over(
            &mut bytes,
            &(labels_size_orig + (new_labels_num * 8) as u64).to_le_bytes(),
            &mut (labels_iter - 8),
        );

        res.extend(&bytes[0..12]);

        res.extend(&bytes[header_origin..(header_origin + 12 + header_size_orig as usize)]);

        res.extend(
            &bytes[constraints_origin..(constraints_origin + 12 + constraints_size_orig as usize)],
        );
        res.extend(&new_constraints);

        res.extend(&bytes[labels_origin..(labels_origin + 12 + labels_size_orig as usize)]);

        for i in 0..new_labels_num {
            res.extend(&((signal_id + i as u32) as u64).to_le_bytes())
        }

        res.shrink_to_fit();
        Ok(res)
    }
}

impl<const CHUNKS_TOTAL: usize, const LOOKUP_SIZE: usize> Computable
    for Lookup<CHUNKS_TOTAL, LOOKUP_SIZE>
{
    type Input = LookupInput;

    fn process(input: Self::Input, layer: &mut Box<Self>) {
        layer.rand = input.rand;

        (0..LOOKUP_SIZE).for_each(|i| {
            layer.inv2[i] = mod_inverse(layer.rand + Int256::from(i));
            layer.prod[i] = field_mult(layer.inv2[i], Int256::from(input.frequencies[i]));
        });

        (0..CHUNKS_TOTAL).for_each(|i| {
            layer.inv1[i] = layer.inv2[input.chunks[i] as usize];
        });
    }
}
