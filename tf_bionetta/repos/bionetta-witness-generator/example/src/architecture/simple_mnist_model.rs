use crate::weights::simple_mnist_model::*;
use macro_utils::{Default, Extractable, Precomputable};
use serde_json::{json, Value};
use traits::{
    auxfunc::field_mult, domains::Int256, extractable::Computable, input_loader::InputWthFeatures,
};
use witness_generator::{
    activation::leaky_relu::VectorLeakyReLUwithCutPrecision,
    hash::poseidon_any::PoseidonWrapper,
    layer::dense::{Dense, Flatten},
    verify_dist::verify_dist::VerifyDist,
};

type layer1CompAlias = Flatten<28, 28, 1, 64, 784>;
type layer2CompAlias = VectorLeakyReLUwithCutPrecision<64, 15, 30, 5>;
type layer3CompAlias = Dense<64, 10>;
type lastLayerCompAlias = VectorLeakyReLUwithCutPrecision<10, 15, 30, 0>;
type layer4CompAlias = VerifyDist<10>;

pub type MnistInput = InputWthFeatures<28, 28, 1, 10>;

#[derive(Extractable, Precomputable, Default)]
pub struct SimpleMnistModel {
    image: [[[Int256; 28]; 28]; 1],
    address: Int256,
    addressSquare: Int256,
    nonce: Int256,
    nonceSquare: Int256,
    threshold: Int256,
    nonceOut: Int256,

    isCompleted: u8,
    features: [Int256; 10],
    hash_features: PoseidonWrapper<10>,
    featuresHash: Int256,

    layer1Comp: layer1CompAlias,
    layer2Comp: layer2CompAlias,
    layer3Comp: layer3CompAlias,
    lastLayerComp: lastLayerCompAlias,
    verifier: layer4CompAlias,
}

impl SimpleMnistModel {
    pub fn new(inp: MnistInput, layer: &mut Self) -> Self {
        let image = inp.image;
        let address = inp.address;
        let addressSquare = field_mult(inp.address, inp.address);
        let nonce = inp.address;
        let nonceSquare = field_mult(inp.nonce, inp.nonce);

        let hash_features: PoseidonWrapper<10> = PoseidonWrapper::new(inp.features);
        let featuresHash: Int256 = hash_features.out();

        layer1CompAlias::process(
            inp.image,
            get_dense_W(&dense_W),
            get_dense_b(&dense_b),
            &mut layer.layer1Comp,
        );
        layer2CompAlias::process(layer.layer1Comp.out, &mut layer.layer2Comp);
        layer3CompAlias::process(
            layer.layer2Comp.out,
            *get_dense_1_W(&dense_1_W),
            *get_dense_1_b(&dense_1_b),
            &mut layer.layer3Comp,
        );
        lastLayerCompAlias::process(layer.layer3Comp.out, &mut layer.lastLayerComp);
        layer4CompAlias::process(
            layer.lastLayerComp.out,
            inp.features,
            inp.threshold,
            &mut layer.verifier,
        );
        layer.isCompleted = layer.verifier.out;

        Self {
            image: inp.image,
            address: inp.address,
            addressSquare: field_mult(inp.address, inp.address),
            nonce: inp.nonce,
            nonceSquare: field_mult(inp.nonce, inp.nonce),
            threshold: inp.threshold,
            nonceOut: inp.nonce,
            isCompleted,
            features: inp.features,
            hash_features,
            featuresHash,
            layer1Comp,
            layer2Comp,
            layer3Comp,
            lastLayerComp,
            verifier,
        }
    }
}

impl Computable for SimpleMnistModel {
    
    type Input = MnistInput;

    fn new(input: Self::Input) -> Self {
        Self::new(input)
    }
}