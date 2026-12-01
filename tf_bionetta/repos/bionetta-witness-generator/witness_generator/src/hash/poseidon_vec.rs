use crate::hash::constants_poseidon::{POSEIDON_C, POSEIDON_M, POSEIDON_P, POSEIDON_S};
use crate::int::arithmetic::GetSumOfNElementsVec;
use macro_utils::CircuitIntrospectDynamic;
use traits::auxfunc::field_mult;
use traits::introspect::CircuitNode;
use traits::shaped_array::{Array, ShapedVec, ShapedVec2d};
use traits::{auxfunc::field_sum, domains::Int256};

#[derive(CircuitIntrospectDynamic)]
pub struct Sigma {
    inp: Int256,
    pub out: Int256,
    in2: Int256,
    in4: Int256,
}

impl Sigma {
    pub fn new(inp: Int256) -> Self {
        let in2: Int256 = field_mult(inp, inp);
        let in4: Int256 = field_mult(in2, in2);
        let out: Int256 = field_mult(inp, in4);

        Self { inp, out, in2, in4 }
    }
}

#[derive(CircuitIntrospectDynamic)]
pub struct Ark {
    inp: ShapedVec<Int256>,
    pub out: ShapedVec<Int256>,
}

impl Ark {
    pub fn new(inp: Vec<Int256>, r: usize, C: &Vec<Int256>) -> Self {
        let mut out: Vec<Int256> = Vec::new();
        for i in 0..inp.len() {
            out.push(field_sum(inp[i], C[i + r]));
        }

        Self {
            inp: ShapedVec::from(inp),
            out: ShapedVec::from(out),
        }
    }
}

#[derive(CircuitIntrospectDynamic)]
pub struct Mix {
    inp: ShapedVec<Int256>,
    pub out: ShapedVec<Int256>,
    sum: ShapedVec<GetSumOfNElementsVec>,
}

impl Mix {
    pub fn new(inp: Vec<Int256>, M: &Vec<Vec<Int256>>) -> Self {
        let mut sum: Vec<GetSumOfNElementsVec> = Vec::new();
        let mut out = Vec::new();
        for i in 0..inp.len() {
            let mut temp = Vec::new();
            for j in 0..inp.len() {
                temp.push(field_mult(M[j][i], inp[j]));
            }
            sum.push(GetSumOfNElementsVec::new(temp));
            out.push(sum[i].out);
        }

        Self {
            inp: ShapedVec::from(inp),
            out: ShapedVec::from(out),
            sum: ShapedVec::from(sum),
        }
    }
}

#[derive(CircuitIntrospectDynamic)]
pub struct MixLast {
    inp: ShapedVec<Int256>,
    pub out: Int256,
    sum: GetSumOfNElementsVec,
}

impl MixLast {
    fn new(inp: Vec<Int256>, M: &Vec<Vec<Int256>>, s: usize) -> Self {
        let mut temp = Vec::new();
        for j in 0..inp.len() {
            temp.push(field_mult(M[j][s], inp[j]));
        }
        let sum = GetSumOfNElementsVec::new(temp);
        let out = sum.out;

        Self {
            inp: ShapedVec::from(inp),
            out,
            sum,
        }
    }
}

#[derive(CircuitIntrospectDynamic)]
pub struct MixS {
    inp: ShapedVec<Int256>,
    pub out: ShapedVec<Int256>,
    sum: GetSumOfNElementsVec,
}

impl MixS {

    pub fn new(inp: Vec<Int256>, S: &Vec<Int256>, r: usize) -> Self {
        let mut temp = Vec::new();
        let t = inp.len();
        for i in 0..inp.len() {
            temp.push(field_mult(S[(t * 2 - 1) * r + i], inp[i]));
        }
        let sum = GetSumOfNElementsVec::new(temp);
        let mut out: Vec<Int256> = Vec::new();
        out.push(sum.out);
        for i in 1..t {
            out.push(field_sum(
                inp[i],
                field_mult(inp[0], S[(t * 2 - 1) * r + t + i - 1]),
            ));
        }

        Self {
            inp: ShapedVec::from(inp),
            out: ShapedVec::from(out),
            sum,
        }
    }
}

#[derive(CircuitIntrospectDynamic)]
pub struct PoseidonEx<const N_OUTS: usize> {
    inputs: ShapedVec<Int256>,
    initialState: Int256,
    pub out: Array<N_OUTS, Int256>,

    ark: ShapedVec<Ark>,
    sigmaF: ShapedVec2d<Sigma>,
    sigmaP: ShapedVec<Sigma>,
    mix: ShapedVec<Mix>,
    mixS: ShapedVec<MixS>,
    mixLast: ShapedVec<MixLast>,
}

impl<const N_OUTS: usize> PoseidonEx<N_OUTS> {
    pub fn new(inputs: Vec<Int256>, initialState: Int256) -> Self {
        const N_ROUNDS_P: [usize; 16] = [
            56, 57, 56, 60, 60, 63, 64, 63, 60, 66, 60, 65, 70, 60, 64, 68,
        ];
        let t = inputs.len() + 1;
        let nRoundsF = 8;
        let nRoundsP = N_ROUNDS_P[t - 2];
        let C = POSEIDON_C(t);
        let S = POSEIDON_S(t);
        let M = POSEIDON_M(t);
        let P = POSEIDON_P(t);

        let mut ark: Vec<Ark> = Vec::new();
        let mut temp: Vec<Int256> = Vec::new();
        for j in 0..t {
            if j > 0 {
                temp.push(inputs[j - 1]);
            } else {
                temp.push(initialState);
            }
        }
        ark.push(Ark::new(temp, 0, &C));

        let mut sigmaF: Vec<Vec<Sigma>> = Vec::new();
        let mut mix: Vec<Mix> = Vec::new();

        for r in 0..(nRoundsF / 2 - 1) {
            sigmaF.push(Vec::new());
            for j in 0..t {
                let temp_2: Int256;
                if r == 0 {
                    temp_2 = ark[0].out[j];
                } else {
                    temp_2 = mix[r - 1].out[j];
                }
                sigmaF[r].push(Sigma::new(temp_2));
            }
            let mut temp_3: Vec<Int256> = Vec::new();

            for j in 0..t {
                temp_3.push(sigmaF[r][j].out);
            }

            ark.push(Ark::new(temp_3, (r + 1) * t, &C));

            let mut temp_4: Vec<Int256> = Vec::new();

            for j in 0..t {
                temp_4.push(ark[r + 1].out[j]);
            }
            mix.push(Mix::new(temp_4, &M));
        }

        sigmaF.push(Vec::new());

        for j in 0..t {
            sigmaF[nRoundsF / 2 - 1].push(Sigma::new(mix[nRoundsF / 2 - 2].out[j]));
        }

        let mut temp_5: Vec<Int256> = Vec::new();
        for j in 0..t {
            temp_5.push(sigmaF[nRoundsF / 2 - 1][j].out);
        }
        ark.push(Ark::new(temp_5, (nRoundsF / 2) * t, &C));

        let mut temp_6: Vec<Int256> = Vec::new();
        for j in 0..t {
            temp_6.push(ark[nRoundsF / 2].out[j]);
        }
        mix.push(Mix::new(temp_6, &P));

        let mut sigmaP: Vec<Sigma> = Vec::new();
        let mut mixS: Vec<MixS> = Vec::new();
        for r in 0..nRoundsP {
            if r == 0 {
                sigmaP.push(Sigma::new(mix[nRoundsF / 2 - 1].out[0]));
            } else {
                sigmaP.push(Sigma::new(mixS[r - 1].out[0]));
            }

            let mut temp_7: Vec<Int256> = Vec::new();
            for j in 0..t {
                if j == 0 {
                    temp_7.push(field_sum(sigmaP[r].out, C[(nRoundsF / 2 + 1) * t + r]));
                } else {
                    if r == 0 {
                        temp_7.push(mix[nRoundsF / 2 - 1].out[j]);
                    } else {
                        temp_7.push(mixS[r - 1].out[j]);
                    }
                }
            }
            mixS.push(MixS::new(temp_7, &S, r));
        }

        for r in 0..(nRoundsF / 2 - 1) {
            sigmaF.push(Vec::new());
            for j in 0..t {
                if r == 0 {
                    sigmaF[nRoundsF / 2 + r].push(Sigma::new(mixS[nRoundsP - 1].out[j]));
                } else {
                    sigmaF[nRoundsF / 2 + r].push(Sigma::new(mix[nRoundsF / 2 + r - 1].out[j]));
                }
            }

            let mut temp_8: Vec<Int256> = Vec::new();

            for j in 0..t {
                temp_8.push(sigmaF[nRoundsF / 2 + r][j].out);
            }
            ark.push(Ark::new(
                temp_8,
                (nRoundsF / 2 + 1) * t + nRoundsP + r * t,
                &C,
            ));

            let mut temp_9: Vec<Int256> = Vec::new();
            for j in 0..t {
                temp_9.push(ark[nRoundsF / 2 + r + 1].out[j]);
            }
            mix.push(Mix::new(temp_9, &M));
        }

        sigmaF.push(Vec::new());
        for j in 0..t {
            sigmaF[nRoundsF - 1].push(Sigma::new(mix[nRoundsF - 2].out[j]));
        }

        let mut mixLast: Vec<MixLast> = Vec::new();

        for i in 0..N_OUTS {
            //mixLast[i] = MixLast(t,M,i);
            let mut temp_10 = Vec::new();
            for j in 0..t {
                temp_10.push(sigmaF[nRoundsF - 1][j].out);
            }
            mixLast.push(MixLast::new(temp_10, &M, i));
        }

        let out = Array::<N_OUTS, Int256>::from_fn(|i| mixLast[i].out);

        Self {
            inputs: ShapedVec::from(inputs),
            initialState,
            out,

            ark: ShapedVec::from(ark),
            sigmaF: ShapedVec2d::from(sigmaF),
            sigmaP: ShapedVec::from(sigmaP),
            mix: ShapedVec::from(mix),
            mixS: ShapedVec::from(mixS),
            mixLast: ShapedVec::from(mixLast),
        }
    }
}

#[derive(CircuitIntrospectDynamic)]
pub struct Poseidon {
    inp: ShapedVec<Int256>,
    pub out: Int256,
    pEx: PoseidonEx<1>,
}

impl Poseidon {
    pub fn new(inp: Vec<Int256>) -> Self {
        let pEx = PoseidonEx::new(inp.clone(), Int256::ZERO);
        let out = pEx.out[0];

        Self {
            inp: ShapedVec::from(inp),
            out,
            pEx,
        }
    }
}
