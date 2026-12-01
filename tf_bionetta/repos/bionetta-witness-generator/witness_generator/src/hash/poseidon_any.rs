use crate::hash::poseidon_vec::Poseidon;
use traits::{
    domains::Int256,
    introspect::{CircuitIntrospect, CircuitIntrospectDynamic, CircuitNode},
    shaped_array::ShapedVec,
};

// POS_SIZE = 16 if nInputs > 16, else POS_SIZE = nInputs
// LAST_POS_SIZE = 0 if nInputs <= 16 else LAST_POS_SIZE = nInputs % 16
// FINAL_POS_SIZE = nInputs \ 16 + 1 if LAST_POS_SIZE != 0, else LAST_POS_SIZE = nInputs \ 16
// PLUS - add +1 to the constant
pub struct PoseidonAny {
    inp: ShapedVec<Int256>,
    out: Int256,

    pub pos: ShapedVec<Poseidon>,
    pub last_pos: Option<Box<Poseidon>>,
    pub final_pos: Option<Box<PoseidonAny>>,
}

impl PoseidonAny {

    pub fn new(inp: Vec<Int256>) -> Self {
        let mut pos: Vec<Poseidon> = Vec::new();
        let last_pos: Option<Box<Poseidon>>;
        let final_pos: Option<Box<PoseidonAny>>;
        let out: Int256;
        let n_inputs = inp.len();

        match n_inputs {
            n if n < 17 => {
                pos.push(Poseidon::new(inp.clone()));
                out = pos[0].out;
                last_pos = None;
                final_pos = None;
            }
            n if n % 16 == 0 => {
                for i in 0..(n_inputs / 16) {
                    let mut tmp = Vec::new();

                    for j in 0..16 {
                        tmp.push(inp[j + 16 * i]);
                    }

                    pos.push(Poseidon::new(tmp));
                }
                let mut tmp = Vec::new();

                for i in 0..n_inputs / 16 {
                    tmp.push(pos[i].out);
                }

                last_pos = None;
                final_pos = Some(Box::new(PoseidonAny::new(tmp)));
                out = final_pos.as_ref().unwrap().out;
            }
            _ => {
                for i in 0..(n_inputs / 16) {
                    let mut tmp = Vec::new();

                    for j in 0..16 {
                        tmp.push(inp[j + 16 * i]);
                    }
                    pos.push(Poseidon::new(tmp));
                }

                let mut tmp = Vec::new();
                for i in 0..n_inputs % 16 {
                    tmp.push(inp[i + 16 * (n_inputs / 16)]);
                }

                last_pos = Some(Box::new(Poseidon::new(tmp)));
                let mut tmp = Vec::new();

                for i in 0..n_inputs / 16 {
                    tmp.push(pos[i].out);
                }

                tmp.push(last_pos.as_ref().unwrap().out);
                final_pos = Some(Box::new(PoseidonAny::new(tmp)));
                out = final_pos.as_ref().unwrap().out;
            }
        }

        Self {
            inp: ShapedVec::from(inp),
            out,
            pos: ShapedVec::from(pos),
            last_pos,
            final_pos,
        }
    }
}

impl CircuitIntrospectDynamic for PoseidonAny {
    const LEAFS_COUNT: usize = 5;

    fn signals_count(&self) -> usize {
        let last_pos_count = if let Some(poseidon) = self.last_pos.as_ref() {
            poseidon.signals_count()
        } else {
            1
        };
        let final_pos_count = if let Some(poseidon) = self.final_pos.as_ref() {
            poseidon.signals_count()
        } else {
            1
        };
        let pos_count =  if self.inp.data.len() > 16 { self.pos.signals_count() } else { self.pos[0].signals_count() };
        self.inp.data.len() + 1 + pos_count + last_pos_count + final_pos_count
    }

    fn get_node(&self) -> CircuitNode {
        CircuitNode::component(Self::LEAFS_COUNT, self.signals_count())
    }

    fn flatten_circuit(&self, values: &mut Vec<Int256>) {
    
        self.inp.flatten_circuit(values);
        values.push(self.out);
        
        if self.inp.data.len() > 16 {
            self.pos.flatten_circuit(values);
        }
        else {
            self.pos[0].flatten_circuit(values);
        }

        if let Some(poseidon) = self.last_pos.as_ref() {
            poseidon.flatten_circuit(values);
        } else {
            values.push(Int256::ZERO);
        }
        if let Some(poseidon) = self.final_pos.as_ref() {
            poseidon.flatten_circuit(values);
        } else {
            values.push(Int256::ZERO);
        }

    }

    fn introspect(&self, name: &str, root: &mut CircuitNode) {
        let mut node = self.get_node();

        self.inp.introspect("inp", &mut node);
        self.out.introspect("out", &mut node);

        if self.inp.data.len() > 16 {
            self.pos.introspect("pos", &mut node);
        }
        else {
            self.pos[0].introspect("pos", &mut node);
        }

        if let Some(poseidon) = self.last_pos.as_ref() {
            poseidon.introspect("last_pos", &mut node);
        }
        else {
            Int256::ZERO.introspect("last_pos", &mut node);
        }

        if let Some(poseidon) = self.final_pos.as_ref() {
            poseidon.introspect("final_pos", &mut node);
        }
        else {
            Int256::ZERO.introspect("final_pos", &mut node);
        }

        root.insert_leaf(name, node);
    }
}

pub struct PoseidonWrapper<const LENGTH: usize> {
    out: Int256,
    hash: PoseidonAny,
}

impl<const LENGTH: usize> PoseidonWrapper<LENGTH> {
    pub fn new(input: [Int256; LENGTH]) -> Self {
        assert!(LENGTH <= 512);

        let hash: PoseidonAny = PoseidonAny::new(input.to_vec());
        let out: Int256 = hash.out;

        Self { out, hash }
    }

    pub fn out(&self) -> Int256 {
        self.out
    }
}

impl<const LENGTH: usize> CircuitIntrospect for PoseidonWrapper<LENGTH> {
    const LEAFS_COUNT: usize = 5;

    fn signals_count() -> usize {
        let instance = Self::new(core::array::from_fn(|_| Int256::ZERO));
        instance.hash.signals_count()
    }

    fn get_node() -> CircuitNode {
        let instance = Self::new(core::array::from_fn(|_| Int256::ZERO));
        instance.hash.get_node()
    }

    fn flatten_circuit(&self, values: &mut Vec<Int256>) {
        self.hash.flatten_circuit(values);
    }

    fn introspect(name: &str, root: &mut CircuitNode) {
        let instance = Self::new(core::array::from_fn(|_| Int256::ZERO));
        instance.hash.introspect(name, root);
    }
}

#[cfg(feature = "prec_track")]
mod poseidon_prec_tracker {

    use super::PoseidonWrapper;
    use traits::prec_track::TrackerSpecializator;

    impl<const LENGTH: usize> TrackerSpecializator for PoseidonWrapper<LENGTH> {
        fn out(&self) -> u32 {
            0
        }
    }
}
