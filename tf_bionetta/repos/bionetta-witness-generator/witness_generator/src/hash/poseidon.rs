use crate::hash::constants_poseidon::{POSEIDON_C, POSEIDON_M, POSEIDON_P, POSEIDON_S};
use crate::int::arithmetic::GetSumOfNElementsFork;
use traits::introspect::{self, CircuitIntrospect, CircuitNode};
use traits::shaped_array::Array;
use traits::{
    auxfunc::{field_mult, field_sum},
    domains::Int256,
};

pub struct Sigma {
    inp: Int256,
    out: Int256,
    in2: Int256,
    in4: Int256,
}

impl Sigma {
    pub fn new(inp: Int256) -> Self {
        let in2: Int256 = field_mult(inp, inp);
        let in4: Int256 = field_mult(in2, in2);
        let out: Int256 = field_mult(inp, in4);

        Sigma { inp, out, in2, in4 }
    }

    pub fn out(&self) -> Int256 {
        self.out
    }
}

impl CircuitIntrospect for Sigma {
    const SIGNALS_COUNT: usize = 4 * <Int256 as traits::introspect::CircuitIntrospect>::SIGNALS_COUNT;
    const LEAFS_COUNT: usize = 4usize;

    fn is_signal() -> bool {
        false
    }

    fn get_node() -> CircuitNode {
        CircuitNode::component(Self::LEAFS_COUNT, Self::SIGNALS_COUNT)
    }

    fn flatten_circuit(&self, values: &mut Vec<Int256>) {
        self.inp.flatten_circuit(values);
        self.out.flatten_circuit(values);
        self.in2.flatten_circuit(values);
        self.in4.flatten_circuit(values);
    }

    fn introspect(name: &str, root: &mut CircuitNode) {
        let mut node = Self::get_node();
        <Int256 as traits::introspect::CircuitIntrospect>::introspect(
            "inp",
            &mut node,
        );
        <Int256 as traits::introspect::CircuitIntrospect>::introspect(
            "out",
            &mut node,
        );
        <Int256 as traits::introspect::CircuitIntrospect>::introspect(
            "in2",
            &mut node,
        );
        <Int256 as traits::introspect::CircuitIntrospect>::introspect(
            "in4",
            &mut node,
        );
        root.insert_leaf(name, node);
    }
}


pub struct Ark<const t: usize> {
    inp: Array<t, Int256>,
    out: Array<t, Int256>,
}

impl<const t: usize> Ark<t> {
    pub fn new(inp: [Int256; t], r: usize, C: &Vec<Int256>) -> Self {
        let mut out: [Int256; t] = [Int256::ZERO; t];
        for i in 0..t {
            out[i] = field_sum(inp[i], C[i + r]);
        }

        Ark {
            inp: Array::from(inp),
            out: Array::from(out),
        }
    }

    pub fn out(&self) -> &Array<t, Int256> {
        &self.out
    }
}

impl<const t: usize> CircuitIntrospect for Ark<t> {
    const SIGNALS_COUNT: usize = 2 * <Array<t, Int256> as traits::introspect::CircuitIntrospect>::SIGNALS_COUNT;
    const LEAFS_COUNT: usize = 2;
    
    fn is_signal() -> bool {
        false
    }

    fn get_node() -> CircuitNode {
        CircuitNode::component(Self::LEAFS_COUNT, Self::SIGNALS_COUNT)
    }

    fn flatten_circuit(&self, values: &mut Vec<Int256>) {
        self.inp.flatten_circuit(values);
        self.out.flatten_circuit(values);
    }

    fn introspect(name: &str, root: &mut CircuitNode) {
        let mut node = Self::get_node();
        <Array<t, Int256> as traits::introspect::CircuitIntrospect>::introspect(
            "inp",
            &mut node,
        );
        <Array<t, Int256> as traits::introspect::CircuitIntrospect>::introspect(
            "out",
            &mut node,
        );
        root.insert_leaf(name, node);
    }
}


pub struct Mix<const t: usize> {
    inp: Array<t, Int256>,
    out: Array<t, Int256>,
    sum: Array<t, GetSumOfNElementsFork<t>>,
}

impl<const t: usize> Mix<t> {
    pub fn new(inp: [Int256; t], M: &Vec<Vec<Int256>>) -> Self {
        let sum: [GetSumOfNElementsFork<t>; t] = core::array::from_fn(|i| {
            GetSumOfNElementsFork::new(core::array::from_fn(|j| field_mult(M[j][i], inp[j])))
        });
        let out = core::array::from_fn(|i| sum[i].out());

        Mix {
            inp: Array::from(inp),
            out: Array::from(out),
            sum: Array::from(sum),
        }
    }

    pub fn out(&self) -> &Array<t, Int256> {
        &self.out
    }
}

impl<const t: usize> CircuitIntrospect for Mix<t> {
    const SIGNALS_COUNT: usize =
        2 * <Array<t, Int256> as traits::introspect::CircuitIntrospect>::SIGNALS_COUNT +
        <Array<t, GetSumOfNElementsFork<t>> as traits::introspect::CircuitIntrospect>::SIGNALS_COUNT;
    const LEAFS_COUNT: usize = 3;

    fn is_signal() -> bool {
        false
    }

    fn get_node() -> CircuitNode {
        CircuitNode::component(Self::LEAFS_COUNT, Self::SIGNALS_COUNT)
    }

    fn flatten_circuit(&self, values: &mut Vec<Int256>) {
        self.inp.flatten_circuit(values);
        self.out.flatten_circuit(values);
        self.sum.flatten_circuit(values);
    }

    fn introspect(name: &str, root: &mut CircuitNode) {
        let mut node = Self::get_node();
        <Array<t, Int256> as traits::introspect::CircuitIntrospect>::introspect(
            "inp",
            &mut node,
        );
        <Array<t, Int256> as traits::introspect::CircuitIntrospect>::introspect(
            "out",
            &mut node,
        );
        <Array<t, GetSumOfNElementsFork<t>> as traits::introspect::CircuitIntrospect>::introspect(
            "sum",
            &mut node,
        );
        root.insert_leaf(name, node);
    }
}


pub struct MixLast<const t: usize> {
    inp: Array<t, Int256>,
    out: Int256,
    sum: GetSumOfNElementsFork<t>,
}

impl<const t: usize> MixLast<t> {
    fn new(inp: [Int256; t], M: &Vec<Vec<Int256>>, s: usize) -> Self {
        let sum: GetSumOfNElementsFork<t> =
            GetSumOfNElementsFork::new(core::array::from_fn(|j| field_mult(M[j][s], inp[j])));
        let out = sum.out();

        MixLast {
            inp: Array::from(inp),
            out,
            sum
        }
    }

    pub fn out(&self) -> Int256 {
        self.out
    }
}

impl<const t: usize> CircuitIntrospect for MixLast<t> {
    const SIGNALS_COUNT: usize = 1 + 
        <Array<t, Int256> as traits::introspect::CircuitIntrospect>::SIGNALS_COUNT +
        <GetSumOfNElementsFork<t> as traits::introspect::CircuitIntrospect>::SIGNALS_COUNT;
    const LEAFS_COUNT: usize = 3;

    fn is_signal() -> bool {
        false
    }

    fn get_node() -> CircuitNode {
        CircuitNode::component(Self::LEAFS_COUNT, Self::SIGNALS_COUNT)
    }

    fn flatten_circuit(&self, values: &mut Vec<Int256>) {
        self.inp.flatten_circuit(values);
        self.out.flatten_circuit(values);
        self.sum.flatten_circuit(values);
    }

    fn introspect(name: &str, root: &mut CircuitNode) {
        let mut node = Self::get_node();
        <Int256 as traits::introspect::CircuitIntrospect>::introspect(
            "inp",
            &mut node,
        );
        <Int256 as traits::introspect::CircuitIntrospect>::introspect(
            "out",
            &mut node,
        );
        <Int256 as traits::introspect::CircuitIntrospect>::introspect(
            "sum",
            &mut node,
        );
        root.insert_leaf(name, node);
    }
}


pub struct MixS<const t: usize> {
    inp: Array<t, Int256>,
    out: Array<t, Int256>,
    sum: GetSumOfNElementsFork<t>,
}

impl<const t: usize> MixS<t> {
    pub fn new(inp: [Int256; t], S: &Vec<Int256>, r: usize) -> Self {
        let sum: GetSumOfNElementsFork<t> = GetSumOfNElementsFork::new(core::array::from_fn(|i| {
            field_mult(S[(t * 2 - 1) * r + i], inp[i])
        }));
        let mut out: [Int256; t] = [Int256::ZERO; t];
        out[0] = sum.out();
        for i in 1..t {
            out[i] = field_sum(inp[i], field_mult(inp[0], S[(t * 2 - 1) * r + t + i - 1]));
        }

        MixS {
            inp: Array::from(inp),
            out: Array::from(out),
            sum,
        }
    }

    pub fn out(&self) -> &Array<t, Int256> {
        &self.out
    }
}

impl<const t: usize> CircuitIntrospect for MixS<t> {
    const SIGNALS_COUNT: usize =
        2 * <Array<t, Int256> as traits::introspect::CircuitIntrospect>::SIGNALS_COUNT +
        <GetSumOfNElementsFork<t> as traits::introspect::CircuitIntrospect>::SIGNALS_COUNT;
    const LEAFS_COUNT: usize = 3;

    fn is_signal() -> bool {
        false
    }

    fn get_node() -> CircuitNode {
        CircuitNode::component(Self::LEAFS_COUNT, Self::SIGNALS_COUNT)
    }

    fn flatten_circuit(&self, values: &mut Vec<Int256>) {
        self.inp.flatten_circuit(values);
        self.out.flatten_circuit(values);
        self.sum.flatten_circuit(values);
    }

    fn introspect(name: &str, root: &mut CircuitNode) {
        let mut node = Self::get_node();
        <Array<t, Int256> as traits::introspect::CircuitIntrospect>::introspect(
            "inp",
            &mut node,
        );
        <Array<t, Int256> as traits::introspect::CircuitIntrospect>::introspect(
            "out",
            &mut node,
        );
        <GetSumOfNElementsFork<t> as traits::introspect::CircuitIntrospect>::introspect(
            "sum",
            &mut node,
        );
        root.insert_leaf(name, node);
    }
}

pub struct PoseidonEx<const nInputs: usize, const nOuts: usize, const t: usize> {
    inputs: Array<nInputs, Int256>,
    initialState: Int256,
    out: Array<nOuts, Int256>,

    ark: Vec<Ark<t>>,
    sigmaF: Vec<Vec<Sigma>>,
    sigmaP: Vec<Sigma>,
    mix: Vec<Mix<t>>,
    mixS: Vec<MixS<t>>,
    mixLast: Vec<MixLast<t>>,
    pub signals_count: usize,
}

impl<const nInputs: usize, const nOuts: usize, const t: usize> PoseidonEx<nInputs, nOuts, t> {
    const LEAFS_COUNT: usize = 9;

    pub fn new(inputs: [Int256; nInputs], initialState: Int256) -> Self {
        const N_ROUNDS_P: [usize; 16] = [
            56, 57, 56, 60, 60, 63, 64, 63, 60, 66, 60, 65, 70, 60, 64, 68,
        ];
        let nRoundsF = 8;
        let nRoundsP = N_ROUNDS_P[t - 2];
        let C = POSEIDON_C(t);
        let S = POSEIDON_S(t);
        let M = POSEIDON_M(t);
        let P = POSEIDON_P(t);

        let mut ark: Vec<Ark<t>> = Vec::new();
        let mut temp: [Int256; t] = [Int256::ZERO; t];
        for j in 0..t {
            if j > 0 {
                temp[j] = inputs[j - 1];
            } else {
                temp[j] = initialState;
            }
        }
        ark.push(Ark::new(temp, 0, &C));

        let mut sigmaF: Vec<Vec<Sigma>> = Vec::new();
        let mut mix: Vec<Mix<t>> = Vec::new();

        for r in 0..(nRoundsF / 2 - 1) {
            sigmaF.push(Vec::new());
            for j in 0..t {
                let temp_2: Int256;
                if r == 0 {
                    temp_2 = ark[0].out()[j];
                } else {
                    temp_2 = mix[r - 1].out()[j];
                }
                sigmaF[r].push(Sigma::new(temp_2));
            }
            let mut temp_3: [Int256; t] = [Int256::ZERO; t];

            for j in 0..t {
                temp_3[j] = sigmaF[r][j].out();
            }

            ark.push(Ark::new(temp_3, (r + 1) * t, &C));

            let mut temp_4: [Int256; t] = [Int256::ZERO; t];

            for j in 0..t {
                temp_4[j] = ark[r + 1].out()[j];
            }
            mix.push(Mix::new(temp_4, &M));
        }

        sigmaF.push(Vec::new());

        for j in 0..t {
            sigmaF[nRoundsF / 2 - 1].push(Sigma::new(mix[nRoundsF / 2 - 2].out()[j]));
        }

        let mut temp_5: [Int256; t] = [Int256::ZERO; t];
        for j in 0..t {
            temp_5[j] = sigmaF[nRoundsF / 2 - 1][j].out();
        }
        ark.push(Ark::new(temp_5, (nRoundsF / 2) * t, &C));

        let mut temp_6: [Int256; t] = [Int256::ZERO; t];
        for j in 0..t {
            temp_6[j] = ark[nRoundsF / 2].out()[j];
        }
        mix.push(Mix::new(temp_6, &P));

        let mut sigmaP: Vec<Sigma> = Vec::new();
        let mut mixS: Vec<MixS<t>> = Vec::new();
        for r in 0..nRoundsP {
            if r == 0 {
                sigmaP.push(Sigma::new(mix[nRoundsF / 2 - 1].out()[0]));
            } else {
                sigmaP.push(Sigma::new(mixS[r - 1].out()[0]));
            }

            let mut temp_7: [Int256; t] = [Int256::ZERO; t];
            for j in 0..t {
                if j == 0 {
                    temp_7[j] = field_sum(sigmaP[r].out(), C[(nRoundsF / 2 + 1) * t + r]);
                } else {
                    if r == 0 {
                        temp_7[j] = mix[nRoundsF / 2 - 1].out()[j];
                    } else {
                        temp_7[j] = mixS[r - 1].out()[j];
                    }
                }
            }
            mixS.push(MixS::new(temp_7, &S, r));
        }

        for r in 0..(nRoundsF / 2 - 1) {
            sigmaF.push(Vec::new());
            for j in 0..t {
                if r == 0 {
                    sigmaF[nRoundsF / 2 + r].push(Sigma::new(mixS[nRoundsP - 1].out()[j]));
                } else {
                    sigmaF[nRoundsF / 2 + r].push(Sigma::new(mix[nRoundsF / 2 + r - 1].out()[j]));
                }
            }

            let mut temp_8: [Int256; t] = [Int256::ZERO; t];

            for j in 0..t {
                temp_8[j] = sigmaF[nRoundsF / 2 + r][j].out();
            }
            ark.push(Ark::new(
                temp_8,
                (nRoundsF / 2 + 1) * t + nRoundsP + r * t,
                &C,
            ));

            let mut temp_9: [Int256; t] = [Int256::ZERO; t];
            for j in 0..t {
                temp_9[j] = ark[nRoundsF / 2 + r + 1].out[j];
            }
            mix.push(Mix::new(temp_9, &M));
        }

        sigmaF.push(Vec::new());
        for j in 0..t {
            sigmaF[nRoundsF - 1].push(Sigma::new(mix[nRoundsF - 2].out()[j]));
        }

        let mut mixLast: Vec<MixLast<t>> = Vec::new();

        for i in 0..nOuts {
            //mixLast[i] = MixLast(t,M,i);
            let mut temp_10 = [Int256::ZERO; t];
            for j in 0..t {
                temp_10[j] = sigmaF[nRoundsF - 1][j].out();
            }
            mixLast.push(MixLast::new(temp_10, &M, i));
        }

        let out = Array::<nOuts, Int256>::from_fn(|i| mixLast[i].out());

        let ark_count: usize = ark.len() * Ark::<t>::SIGNALS_COUNT;
        let sigmaF_count: usize = sigmaF.iter().map(|elem| elem.len() * Sigma::SIGNALS_COUNT).sum();
        let sigmaP_count: usize = sigmaP.len() * Sigma::SIGNALS_COUNT;
        let mix_count: usize = mix.len() * Mix::<t>::SIGNALS_COUNT;
        let mixS_count: usize = mixS.len() * MixS::<t>::SIGNALS_COUNT;
        let mixLast_count: usize = mixLast.len() * MixLast::<t>::SIGNALS_COUNT;
        let signals_count: usize = inputs.len() + 1 + nOuts + ark_count + sigmaF_count + sigmaP_count + mix_count + mixS_count + mixLast_count;

        PoseidonEx {
            inputs: Array::from(inputs),
            initialState,
            out,

            ark,
            sigmaF,
            sigmaP,
            mix,
            mixS,
            mixLast,
            signals_count,
        }
    }

    pub fn out(&self) -> &Array<nOuts, Int256> {
        &self.out
    }

    pub fn is_signal(&self) -> bool {
        false
    }

    pub fn get_node(&self) -> CircuitNode {
        CircuitNode::component(Self::LEAFS_COUNT, self.signals_count)
    }

    pub fn flatten_circuit(&self, values: &mut Vec<Int256>) {
        self.inputs.flatten_circuit(values);
        self.initialState.flatten_circuit(values);
        self.out.flatten_circuit(values);

        self.ark.iter().for_each(|val| val.flatten_circuit(values));
        self.sigmaF.iter().for_each(|vec| vec.iter().for_each(|val| val.flatten_circuit(values)));
        self.sigmaP.iter().for_each(|val| val.flatten_circuit(values));
        self.mix.iter().for_each(|val| val.flatten_circuit(values));
        self.mixS.iter().for_each(|val| val.flatten_circuit(values));
        self.mixLast.iter().for_each(|val| val.flatten_circuit(values));
    }

    pub fn introspect(&self, name: &str, root: &mut CircuitNode) {
        let mut node = self.get_node();
        <Array<nInputs, Int256> as traits::introspect::CircuitIntrospect>::introspect(
            "inputs",
            &mut node,
        );
        <Int256 as traits::introspect::CircuitIntrospect>::introspect(
            "initialState",
            &mut node,
        );
        <Array<nOuts, Int256> as traits::introspect::CircuitIntrospect>::introspect(
            "out",
            &mut node,
        );

        <Int256 as traits::introspect::CircuitIntrospect>::introspect(
            "ark",
            &mut node,
        );
        <Int256 as traits::introspect::CircuitIntrospect>::introspect(
            "sigmaF",
            &mut node,
        );
        <Int256 as traits::introspect::CircuitIntrospect>::introspect(
            "sigmaP",
            &mut node,
        );
        <Int256 as traits::introspect::CircuitIntrospect>::introspect(
            "mix",
            &mut node,
        );
        <Int256 as traits::introspect::CircuitIntrospect>::introspect(
            "mixS",
            &mut node,
        );
        <Int256 as traits::introspect::CircuitIntrospect>::introspect(
            "mixLast",
            &mut node,
        );
        root.insert_leaf(name, node);
    }
}

pub struct Poseidon<const nInputs: usize, const t: usize> {
    inp: Array::<nInputs, Int256>,
    out: Int256,
    pEx: PoseidonEx<nInputs, 1, t>,
    pub signals_count: usize,
}

impl<const nInputs: usize, const t: usize> Poseidon<nInputs, t> {
    const LEAFS_COUNT: usize = 3;

    pub fn new(inp: [Int256; nInputs]) -> Self {
        let pEx = PoseidonEx::new(inp, Int256::ZERO);
        let out = pEx.out()[0];
        let signals_count = nInputs + 1 + pEx.signals_count;

        Poseidon {
            inp: Array::from(inp),
            out,
            pEx,
            signals_count,
        }
    }

    pub fn out(&self) -> Int256 {
        self.out
    }

    pub fn is_signal(&self) -> bool {
        false
    }

    pub fn get_node(&self) -> CircuitNode {
        CircuitNode::component(Self::LEAFS_COUNT, self.signals_count)
    }

    pub fn flatten_circuit(&self, values: &mut Vec<Int256>) {
        self.inp.flatten_circuit(values);
        self.out.flatten_circuit(values);
        self.pEx.flatten_circuit(values);
    }

    pub fn introspect(&self, name: &str, root: &mut CircuitNode) {
        let mut node = self.get_node();
        <Array::<nInputs, Int256> as traits::introspect::CircuitIntrospect>::introspect(
            "inp",
            &mut node,
        );
        <Int256 as traits::introspect::CircuitIntrospect>::introspect(
            "out",
            &mut node,
        );
        <Int256 as traits::introspect::CircuitIntrospect>::introspect(
            "pEx",
            &mut node,
        );
        root.insert_leaf(name, node);
    }
}
