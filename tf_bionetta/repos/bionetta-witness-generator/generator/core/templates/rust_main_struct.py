from typing import List, Dict, Any

from core.logging import VerboseMode
from core.rust_layers import VerifyDist, LeakyReLU, CutPrecision, PostActivation
from core.rust_layer import RustLayer
from core.templates.rust_helper import init_inputs
from core.utils import(
    Consts,
    UltraGroth,
    Groth16,
)


def get_layers_from_specification(layer_specifications: List[Dict[str, Any]]) -> List[RustLayer]:
    layers: List[RustLayer] = []

    for ind, layer_specification in enumerate(layer_specifications, start=1):
        layers.append(RustLayer.create_layer(
            layer_num=ind,
            layer_specification=layer_specification,
        ))
    return layers


def load_crates(layers: List[Dict[str, Any]]):
    rust_code = "use macro_utils::{CircuitIntrospect, Lookupable};\n"
    rust_code += f"""use traits::{{
    numeric::FIELD_BITS,
    auxfunc::field_mult,
    domains::Int256,
    input_loader::InputWthFeatures,
    introspect::CircuitNode,
    processing::{{Computable, Lookupable}},
    shaped_array::{{Array, Array2d, Array3d, ShapedArray}},
}};
"""

    if layers[-1]['type'] == VerifyDist.TYPE_NAME:
        rust_code += f"\nuse witness_generator::hash::poseidon_any::PoseidonWrapper;\n"
        crates = { LeakyReLU.TYPE_NAME, CutPrecision.TYPE_NAME }
    else:
        rust_code += f"use witness_generator::bitify::comparators::GreaterEqThan;\n"
        crates = set()

    rust_code += f"""use witness_generator::{{
    ActivationBlock,
    activation::generic::ApplyOverShape,\n"""

    for elem in layers:
        crates.add(elem['type'])
        if 'post_activation' in elem.keys():
            crates.add(elem['post_activation']['name'])
    
    if Consts.VERBOSE == VerboseMode.DEBUG:
        Consts.LOGGER.debug(f"Unique Layers: {crates}")

    # TODO: Fix this code too
    macroses = set()
    for crate in crates:
        layer = Consts.get_layer_class_by_type(crate)

        if layer.RUST_CRATE is None:
            continue

        # Gather layers declarated by macroses to end of imports
        if layer.RUST_MACRO:
            for elem in layer.RUST_MACRO:
                macroses.add(str(elem))
        
        imports = "{" + ",".join(map(str, layer.RUST_STRUCT_NAMES)) + "}"
        rust_code += f"    {layer.RUST_CRATE}::{imports},\n"

    rust_code += "    "
    for macro in macroses: 
        rust_code += f"{macro}, "

    rust_code += "\n    layers::precision_incr::PrecisionIncr\n};\n"
    rust_code += f"use crate::weights::{Consts.WEIGHTS}::*;\n"
    return rust_code + "\n"


def create_aliases(layers: List[RustLayer]):
    code = f'pub const P: usize = {Consts.LOWEST_PRECISION};\n'
    if isinstance(Consts.PROVING_BACKEND, UltraGroth):
        code += f'pub const CHUNK_SIZE: usize = {Consts.PROVING_BACKEND.limb_size};\n'

    code += f'''pub type {Consts.STRUCT_NAME}Input = {Consts.INPUT_DECLARATION};\n'''
    for layer in layers:
        code += layer.create_alias()
        if 'post_activation' not in layer.layer_specification.keys():
            continue

        activation_layer = layer.layer_specification['post_activation']

        activation_layer['type'] = PostActivation.TYPE_NAME
        activation_layer['input'] = 'this'

        shape_out = layer.get_output_shape()

        activation_layer = RustLayer.create_layer(layer_specification=activation_layer, layer_num=layer.layer_num)
        code += activation_layer.create_alias(shape=shape_out)

    return code + "\n"


def declare_layers(input_shape: List[int], layers: List[RustLayer]):
    channels, width, height = input_shape

    code = ""
    if isinstance(Consts.PROVING_BACKEND, UltraGroth):
        code += "#[derive(CircuitIntrospect, Lookupable)]"
    elif isinstance(Consts.PROVING_BACKEND, Groth16):
        code += "#[derive(CircuitIntrospect)]"

    code += f"\npub struct {Consts.STRUCT_NAME} {{"
    code += init_inputs(layers[-1], channels, width, height)

    for layer in layers:
        code += layer.declaration()

        if 'post_activation' not in layer.layer_specification.keys():
            continue

        activation_layer = layer.layer_specification['post_activation']

        activation_layer['type'] = PostActivation.TYPE_NAME
        activation_layer['input'] = 'this'

        activation_layer = RustLayer.create_layer(layer_specification=activation_layer, layer_num=layer.layer_num)
        code += activation_layer.declaration()
    
    code += "}\n\n"
    return code


def initialize_layers(layers: List[RustLayer]):
    last_layer = layers[-1]
    code = f"""impl Computable for {Consts.STRUCT_NAME} {{
    type Input = {Consts.INPUT_DECLARATION};

    fn process(inp: Self::Input, layer: &mut Box<Self>) {{
"""
    
    if Consts.CALCULATE_CONSTRAINTS:
        code += "        let mut constraints = 0;\n"

    if last_layer.TYPE_NAME == VerifyDist.TYPE_NAME:
        code += f"""        layer.hash_features = PoseidonWrapper::<{last_layer.layer_specification['length_in']}>::new(inp.features);
        layer.featuresHash = layer.hash_features.out();\n\n"""

    for layer in layers:
        code += layer.initialization()

        if 'post_activation' not in layer.layer_specification.keys():
            continue

        activation_layer = layer.layer_specification['post_activation']

        activation_layer['type'] = PostActivation.TYPE_NAME
        activation_layer['input'] = 'this'

        activation_layer = RustLayer.create_layer(layer_specification=activation_layer, layer_num=layer.layer_num)
        code += activation_layer.initialization()

    if last_layer.TYPE_NAME == VerifyDist.TYPE_NAME:
        code += "        layer.isCompleted = layer.verifier.out;\n"
    else:  # TODO Need to test
        code += f"""        let verifier: GreaterEqThan<254, Int256> =
            GreaterEqThan::new({last_layer.layer_specification['name']}.out(), threshold);
        let isCompleted = layer.verifier.out;
"""
    return code


def add_self_output(layers: List[RustLayer]):
    rust_code = f"""
        layer.image = inp.image.into();
        {f"layer.features = inp.features.into();" if layers[-1].TYPE_NAME == VerifyDist.TYPE_NAME else "" }
        layer.threshold = inp.threshold;
        layer.nonce = inp.nonce;
        layer.nonceSquare = field_mult(inp.nonce, inp.nonce);
        layer.address = inp.address;
        layer.addressSquare = field_mult(inp.address, inp.address);\n"""

    if isinstance(Consts.PROVING_BACKEND, UltraGroth):
        rust_code += """        let mut frequencies = vec![0 as u32; layer.frequencies.data.len()];
        layer.update_frequencies(&mut frequencies);
        layer.frequencies.data.copy_from_slice(&frequencies);\n"""

    if Consts.CALCULATE_CONSTRAINTS:
        if isinstance(Consts.PROVING_BACKEND, UltraGroth):
            adder = Consts.CHUNKS_TOTAL + (1 << (Consts.PROVING_BACKEND.limb_size + 1))
        else:
            adder = 0

        rust_code += f'''
        constraints += {adder};
        println!("Overal number of constraints: {{constraints}}");
'''

    rust_code += '    }\n}'
    return rust_code


# Something like main function for code generator
def generate_architecture_on_rust(input_shape: List[int], layer_specifications: List[Dict[str, Any]]):
    layers = get_layers_from_specification(layer_specifications)
    
    code = ""
    Consts.LOGGER.info("Generate rust architecture file")
    Consts.LOGGER.info("Load crates")
    code += load_crates(layer_specifications)

    Consts.LOGGER.info("Crate alias for layers")
    code += create_aliases(layers)

    Consts.LOGGER.info("Declare layers")
    code += declare_layers(input_shape, layers)

    Consts.LOGGER.info("Initialize layers")
    code += initialize_layers(layers)

    Consts.LOGGER.info("Create architecture object")
    code += add_self_output(layers)

    return code
