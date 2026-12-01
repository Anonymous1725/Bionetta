from typing import List, Dict, Any

from core.rust_layers import(
    VerifyDist,
    L2UnitNormalization,
    EDLightConv2D,
    SEHeavyBlock,
    LeakyReLU,
    ReLU,
    DepthwiseConv2D,
    Conv2D,
    Dense,
    RustLayer
)
from core.utils import(
    Consts,
    UltraGroth
)


# Add a function to check the condition for lookup optimizations for next 2 functions
# Without CHUNK_FOR_NUM multiplier
def calculate_chunks_total(layers: List[Dict[str, Any]]) -> int:
    total_chunks = 0

    for layer in layers:
        if layer['type'] == EDLightConv2D.TYPE_NAME:
            total_chunks += (layer['length_in'] // layer['filter_in']) ** 2 * layer['hidden_size']
        elif layer['type'] == SEHeavyBlock.TYPE_NAME:
            total_chunks += (layer['length'] // layer['filter']) ** 2 * layer['hidden_size']
        elif layer['type'] == L2UnitNormalization.TYPE_NAME:
            total_chunks += layer['input_shape']
        elif layer['type'] == VerifyDist.TYPE_NAME:
            total_chunks += layer['length_in']
        elif layer['type'] == LeakyReLU.TYPE_NAME or layer['type'] == ReLU.TYPE_NAME:
            if len(layer['input_shape']) == 1:
                total_chunks += layer['input_shape'][0]
                continue

            # For TensorReLU
            res = 1
            for elem in layer['input_shape']:
                res *= int(elem)
            total_chunks += res
        elif 'post_activation' in layer.keys():
            if layer['type'] == Conv2D.TYPE_NAME:
                total_chunks += layer['length_out'] * layer['length_out'] * layer['channels_out']
            elif layer['type'] == DepthwiseConv2D.TYPE_NAME:
                total_chunks += layer['length_out'] * layer['length_out'] * layer['channels_out']
            elif layer['type'] == Dense.TYPE_NAME:
                total_chunks += layer['output_neurons']
            else:
                raise NotImplementedError(f"Post_activation not Implemented for {layer['type']}")

    return total_chunks


def check_layers_with_activation(layers: List[Dict[str, Any]]):
    for layer in layers:
        if 'activation' in layer or \
            layer['type'] == L2UnitNormalization.TYPE_NAME or \
            layer['type'] == LeakyReLU.TYPE_NAME or \
            layer['type'] == VerifyDist.TYPE_NAME:
            return True
    return False


def init_inputs(last_layer: RustLayer, channels, height, width):
    if last_layer.TYPE_NAME == VerifyDist.TYPE_NAME:
        features = f"pub features: Array<{last_layer.layer_specification['length_in']}, Int256>,"
        hash_features = f"""    pub hash_features: PoseidonWrapper<{last_layer.layer_specification['length_in']}>,
    pub featuresHash: Int256,\n
"""
    else:
        features = ""
        hash_features = "    pub verifier: GreaterEqThan<254, Int256>,\n\n"


    rust_code = f"""\n    pub image: Array3d<{width}, {height}, {channels}, Int256>,
    {features}
    pub threshold: Int256,
    pub nonce: Int256,
    pub nonceSquare: Int256,
    pub address: Int256,
    pub addressSquare: Int256,
    pub isCompleted: u8,\n\n"""

    if isinstance(Consts.PROVING_BACKEND, UltraGroth):
        rust_code += "    pub frequencies: Array<{1 << CHUNK_SIZE}, u32>,\n"

    rust_code += hash_features
    return rust_code
