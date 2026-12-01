use crate::{
    activation::generic::NewActivation,
    layers::squeeze::{SqueezeAndExcitation, SqueezeAndExcitationWOBatchNorm},
};
use macro_utils::CircuitIntrospect;
use traits::{
    domains::Int256,
    introspect::CircuitNode,
    processing::Lookupable,
    shaped_array::{Array2d, Array3d},
};
use traits::{introspect::CircuitIntrospect, numeric::chunk_num};

pub const fn chunk_cut(chunk_in: usize, lowest_chunk: usize) -> usize {
    chunk_in + 3 * lowest_chunk
}

pub const fn filter_num(length: usize, filter: usize) -> usize {
    length / filter
}

pub const fn filter_squared(filter: usize) -> usize {
    filter * filter
}

pub const fn chunks_total(
    length: usize,
    filter: usize,
    hidden_size: usize,
    chunk_size: usize,
) -> usize {
    filter_num(length, filter) * filter_num(length, filter) * hidden_size * chunk_num(chunk_size)
}

pub const fn chunks_total_local(hidden_size: usize, chunk_size: usize) -> usize {
    hidden_size * chunk_num(chunk_size)
}

#[macro_export]
/// Macro to initialize type of SEHeavy block.
/// ## Arguments
/// - `activation: str` - activation identifier (i.e. "ReLU", "HardSwish" etc.)
/// - `use_batch: str` - flag to use batch norm (choose "batch" or "no-batch")
/// - `length: usize` - 1-st and 2-nd dimensions
/// - `channels: usize` - 3-rd dimension
/// - `hidden_size: usize` - number of activations inside layer
/// - `filer: usize`
/// ### Activation parameters block
/// - `prec_new: usize` - precision after cut
/// - `prec_new: usize` - precision before cut
/// - `*rest: usize` - activation-dependent parameters (such as chunk_size)
/// ---
/// ## Usage example
/// ```rust
/// type SELight = MacroSEHeavyBlock!("LeakyReLU", "no-batch", 20, 3, 10, 5, 15, 30, 5);
/// ```
macro_rules! MacroSEHeavyBlock {

    ($ACTIVATION_TYPE: tt, "batch", $LENGTH: expr, $CHANNELS: expr, $HIDDEN_SIZE: expr, $FILTER: expr, $($PARAMS:tt),*) => {
        $crate::layers::se_heavy::SEHeavyBlock<
        $LENGTH,
        $CHANNELS,
        $HIDDEN_SIZE,
        $FILTER,
        { $crate::layers::se_heavy::filter_num($LENGTH, $FILTER)}, // FILTER_NUM
        { $crate::layers::se_heavy::filter_squared($FILTER)}, // FILTER_SQUARED
        { $crate::take_first!($($PARAMS),*)},
        $crate::match_actv_type_se_light!($ACTIVATION_TYPE, $($PARAMS),*)
        >
    };

    ($ACTIVATION_TYPE: tt, "no-batch", $LENGTH: expr, $CHANNELS: expr, $HIDDEN_SIZE: expr, $FILTER: expr, $($PARAMS:tt),*) => {
        $crate::layers::se_heavy::SEHeavyBlockWOBatchNorm<
        $LENGTH,
        $CHANNELS,
        $HIDDEN_SIZE,
        $FILTER,
        { $crate::layers::se_heavy::filter_num($LENGTH, $FILTER)}, // FILTER_NUM
        { $crate::layers::se_heavy::filter_squared($FILTER)}, // FILTER_SQUARED
        { $crate::take_first!($($PARAMS),*)},
        $crate::match_actv_type_se_light!($ACTIVATION_TYPE, $($PARAMS),*)
        >
    };
}

#[derive(CircuitIntrospect)]
pub struct SEHeavyBlock<
    const LENGTH: usize,
    const CHANNELS: usize,
    const HIDDEN_SIZE: usize,
    const FILTER: usize,
    const FILTER_NUM: usize,
    const FILTER_SQUARED: usize,
    const LOWEST_PREC: usize,
    Activation: CircuitIntrospect + NewActivation,
> {
    pub inp: Array3d<LENGTH, LENGTH, CHANNELS, Int256>,
    pub out: Array3d<LENGTH, LENGTH, CHANNELS, Int256>,

    pub seblocklight: Array2d<
        FILTER_NUM,
        FILTER_NUM,
        SqueezeAndExcitation<
            FILTER,
            FILTER,
            CHANNELS,
            { FILTER_SQUARED },
            HIDDEN_SIZE,
            LOWEST_PREC,
            Activation,
        >,
    >,
}

impl<
    const LENGTH: usize,
    const CHANNELS: usize,
    const HIDDEN_SIZE: usize,
    const FILTER: usize,
    const FILTER_NUM: usize,
    const FILTER_SQUARED: usize,
    const LOWEST_PREC: usize,
    Activation: CircuitIntrospect + NewActivation,
>
    SEHeavyBlock<
        LENGTH,
        CHANNELS,
        HIDDEN_SIZE,
        FILTER,
        FILTER_NUM,
        FILTER_SQUARED,
        LOWEST_PREC,
        Activation,
    >
{
    pub fn process(
        inp: Array3d<LENGTH, LENGTH, CHANNELS, Int256>,

        w1: &[[[[[u64; 4]; CHANNELS]; HIDDEN_SIZE]; FILTER_NUM]; FILTER_NUM],
        w2: &[[[[[u64; 4]; HIDDEN_SIZE]; CHANNELS]; FILTER_NUM]; FILTER_NUM],
        b1: &[[[[u64; 4]; HIDDEN_SIZE]; FILTER_NUM]; FILTER_NUM],
        b2: &[[[[u64; 4]; CHANNELS]; FILTER_NUM]; FILTER_NUM],

        multiplier1: &[[[[u64; 4]; HIDDEN_SIZE]; FILTER_NUM]; FILTER_NUM],
        multiplier2: &[[[[u64; 4]; CHANNELS]; FILTER_NUM]; FILTER_NUM],
        adder1: &[[[[u64; 4]; HIDDEN_SIZE]; FILTER_NUM]; FILTER_NUM],
        adder2: &[[[[u64; 4]; CHANNELS]; FILTER_NUM]; FILTER_NUM],

        layer: &mut Self,
    ) {
        (0..FILTER_NUM).for_each(|r1| {
            (0..FILTER_NUM).for_each(|r2| {
                let temp_inp = core::array::from_fn(|r| {
                    core::array::from_fn(|i| {
                        core::array::from_fn(|j| inp[r][i + r1 * FILTER][j + r2 * FILTER])
                    })
                });

                SqueezeAndExcitation::<
                    FILTER,
                    FILTER,
                    CHANNELS,
                    { FILTER_SQUARED },
                    HIDDEN_SIZE,
                    LOWEST_PREC,
                    Activation,
                >::process(
                    temp_inp.into(),
                    &w1[r1][r2],
                    &w2[r1][r2],
                    &b1[r1][r2],
                    &b2[r1][r2],
                    &multiplier1[r1][r2],
                    &multiplier2[r1][r2],
                    &adder1[r1][r2],
                    &adder2[r1][r2],
                    &mut layer.seblocklight[r1][r2],
                );

                for r in 0..CHANNELS {
                    for i in 0..FILTER {
                        for j in 0..FILTER {
                            layer.out[r][i + r1 * FILTER][j + r2 * FILTER] =
                                layer.seblocklight[r1][r2].out[r][i][j];
                        }
                    }
                }
            });
        });

        layer.inp = inp;
    }
}

#[derive(CircuitIntrospect)]
pub struct SEHeavyBlockWOBatchNorm<
    const LENGTH: usize,
    const CHANNELS: usize,
    const HIDDEN_SIZE: usize,
    const FILTER: usize,
    const FILTER_NUM: usize,
    const FILTER_SQUARED: usize,
    const LOWEST_PREC: usize,
    Activation: CircuitIntrospect + NewActivation,
> {
    pub inp: Array3d<LENGTH, LENGTH, CHANNELS, Int256>,
    pub out: Array3d<LENGTH, LENGTH, CHANNELS, Int256>,

    pub seblocklight: Array2d<
        FILTER_NUM,
        FILTER_NUM,
        SqueezeAndExcitationWOBatchNorm<
            FILTER,
            FILTER,
            CHANNELS,
            { FILTER_SQUARED },
            HIDDEN_SIZE,
            LOWEST_PREC,
            Activation,
        >,
    >,
}

impl<
    const LENGTH: usize,
    const CHANNELS: usize,
    const HIDDEN_SIZE: usize,
    const FILTER: usize,
    const FILTER_NUM: usize,
    const FILTER_SQUARED: usize,
    const LOWEST_PREC: usize,
    Activation: CircuitIntrospect + NewActivation,
>
    SEHeavyBlockWOBatchNorm<
        LENGTH,
        CHANNELS,
        HIDDEN_SIZE,
        FILTER,
        FILTER_NUM,
        FILTER_SQUARED,
        LOWEST_PREC,
        Activation,
    >
{
    pub fn process(
        inp: Array3d<LENGTH, LENGTH, CHANNELS, Int256>,

        w1: &[[[[[u64; 4]; CHANNELS]; HIDDEN_SIZE]; FILTER_NUM]; FILTER_NUM],
        w2: &[[[[[u64; 4]; HIDDEN_SIZE]; CHANNELS]; FILTER_NUM]; FILTER_NUM],
        b1: &[[[[u64; 4]; HIDDEN_SIZE]; FILTER_NUM]; FILTER_NUM],
        b2: &[[[[u64; 4]; CHANNELS]; FILTER_NUM]; FILTER_NUM],

        layer: &mut Self,
    ) {
        (0..FILTER_NUM).for_each(|r1| {
            (0..FILTER_NUM).for_each(|r2| {
                let temp_inp = core::array::from_fn(|r| {
                    core::array::from_fn(|i| {
                        core::array::from_fn(|j| inp[r][i + r1 * FILTER][j + r2 * FILTER])
                    })
                });

                SqueezeAndExcitationWOBatchNorm::<
                    FILTER,
                    FILTER,
                    CHANNELS,
                    { FILTER_SQUARED },
                    HIDDEN_SIZE,
                    LOWEST_PREC,
                    Activation,
                >::process(
                    temp_inp.into(),
                    &w1[r1][r2],
                    &w2[r1][r2],
                    &b1[r1][r2],
                    &b2[r1][r2],
                    &mut layer.seblocklight[r1][r2],
                );

                for r in 0..CHANNELS {
                    for i in 0..FILTER {
                        for j in 0..FILTER {
                            layer.out[r][i + r1 * FILTER][j + r2 * FILTER] =
                                layer.seblocklight[r1][r2].out[r][i][j];
                        }
                    }
                }
            });
        });

        layer.inp = inp;
    }
}

impl<
    const LENGTH: usize,
    const CHANNELS: usize,
    const HIDDEN_SIZE: usize,
    const FILTER: usize,
    const FILTER_NUM: usize,
    const FILTER_SQUARED: usize,
    const LOWEST_PREC: usize,
    Activation: CircuitIntrospect + NewActivation + Lookupable,
> Lookupable
    for SEHeavyBlockWOBatchNorm<
        LENGTH,
        CHANNELS,
        HIDDEN_SIZE,
        FILTER,
        FILTER_NUM,
        FILTER_SQUARED,
        LOWEST_PREC,
        Activation,
    >
{
    const CHUNKS_NUM: usize = FILTER_NUM
        * FILTER_NUM
        * SqueezeAndExcitationWOBatchNorm::<
            FILTER,
            FILTER,
            CHANNELS,
            { FILTER_SQUARED },
            HIDDEN_SIZE,
            LOWEST_PREC,
            Activation,
        >::CHUNKS_NUM;

    fn chunks(&self) -> Vec<&[u32]> {
        let mut res = Vec::new();
        self.seblocklight
            .data
            .as_flattened()
            .iter()
            .for_each(|seblock| {
                res.extend(seblock.chunks());
            });
        res
    }

    fn gather_chunks(&self) -> Vec<u32> {
        let mut res = Vec::with_capacity(Self::CHUNKS_NUM);
        self.seblocklight
            .data
            .as_flattened()
            .iter()
            .for_each(|seblock| {
                seblock.chunks().iter().for_each(|chunk| {
                    res.extend(*chunk);
                });
            });
        res
    }

    fn update_frequencies(&self, frequencies: &mut [u32]) {
        self.seblocklight
            .data
            .as_flattened()
            .iter()
            .for_each(|seblock| {
                seblock.update_frequencies(frequencies);
            });
    }
}

impl<
    const LENGTH: usize,
    const CHANNELS: usize,
    const HIDDEN_SIZE: usize,
    const FILTER: usize,
    const FILTER_NUM: usize,
    const FILTER_SQUARED: usize,
    const LOWEST_PREC: usize,
    Activation: CircuitIntrospect + NewActivation + Lookupable,
> Lookupable
    for SEHeavyBlock<
        LENGTH,
        CHANNELS,
        HIDDEN_SIZE,
        FILTER,
        FILTER_NUM,
        FILTER_SQUARED,
        LOWEST_PREC,
        Activation,
    >
{
    const CHUNKS_NUM: usize = FILTER_NUM
        * FILTER_NUM
        * SqueezeAndExcitationWOBatchNorm::<
            FILTER,
            FILTER,
            CHANNELS,
            { FILTER_SQUARED },
            HIDDEN_SIZE,
            LOWEST_PREC,
            Activation,
        >::CHUNKS_NUM;

    fn chunks(&self) -> Vec<&[u32]> {
        let mut res = Vec::new();
        self.seblocklight
            .data
            .as_flattened()
            .iter()
            .for_each(|seblock| {
                res.extend(seblock.chunks());
            });
        res
    }

    fn gather_chunks(&self) -> Vec<u32> {
        let mut res = Vec::with_capacity(Self::CHUNKS_NUM);
        self.seblocklight
            .data
            .as_flattened()
            .iter()
            .for_each(|seblock| {
                seblock.chunks().iter().for_each(|chunk| {
                    res.extend(*chunk);
                });
            });
        res
    }

    fn update_frequencies(&self, frequencies: &mut [u32]) {
        self.seblocklight
            .data
            .as_flattened()
            .iter()
            .for_each(|seblock| {
                seblock.update_frequencies(frequencies);
            });
    }
}
