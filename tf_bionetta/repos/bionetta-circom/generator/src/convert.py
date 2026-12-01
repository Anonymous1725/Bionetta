"""
Module for converting the Keras API layers to the corresponding Circom components.
"""

from typing import Dict, Any

from src.layers import *
from src.circom_layer import CircomLayer
from src.utils import Consts, UltraGroth


# Layers that should be skipped
SKIP_LAYER_TYPES = [
    'VerifyDist'
]


def convert_layer_to_circom(
    layer: Dict[str, Any],
    layer_id: int,
    precision_in: int,
    base_precision: int,
) -> CircomLayer:
    """
    Converts the given layer to the corresponding Circom component
    
    Args:
        layer: Dict[str, Any] - dictionary with the layer parameters
        layer_id: int - identifier of the layer
        precision_in: int - precision of the input data
        base_precision: int - base precision for the layer
        previous_layer: Dict[str, Any] - dictionary with the previous layer parameters
    """
    
    layer_params = {
        'layer_specification': layer,
        'layer_num': layer_id,
        'precision_multiplicity_in': precision_in,
        'base_precision': base_precision
    }
    
    assert 'type' in layer, 'Layer type not specified'
    layer_type = layer['type']

    if layer_type in SKIP_LAYER_TYPES:
        return None
    
    match layer_type:
        case BatchNorm.TYPE_NAME:
            return BatchNorm(**layer_params)
        case Conv2D.TYPE_NAME:
            return Conv2D(**layer_params)
        case ZeroPadding2D.TYPE_NAME:
            return ZeroPadding2D(**layer_params)
        case Dense.TYPE_NAME:
            return Dense(**layer_params)
        case DepthConv2D.TYPE_NAME:
            return DepthConv2D(**layer_params)
        case EDLightConv2D.TYPE_NAME:
            return EDLightConv2D(**layer_params)
        case GlobalAveragePooling2D.TYPE_NAME:
            return GlobalAveragePooling2D(**layer_params)
        case AveragePooling2D.TYPE_NAME:
            return AveragePooling2D(**layer_params)
        case L2UnitNormalization.TYPE_NAME:
            return L2UnitNormalization(**layer_params)
        case LeakyReLU.TYPE_NAME:
            if isinstance(Consts.PROVING_BACKEND, UltraGroth):
                current_layer = LeakyReLU(**layer_params)
                current_layer.layer_specification['shift'] = Consts.FIELD_BITS
                return current_layer
            return LeakyReLU(**layer_params)
        case ReLU.TYPE_NAME:
            # ReLU is just a leaky relu with a really small coefficient
            current_layer = LeakyReLU(**layer_params)
            current_layer.layer_specification['shift'] = Consts.FIELD_BITS
            return current_layer
        case SEHeavyBlock.TYPE_NAME:
            return SEHeavyBlock(**layer_params)
        case TensorAdd.TYPE_NAME:
            return TensorAdd(**layer_params)
        case HardSigmoid.TYPE_NAME:
            return HardSigmoid(**layer_params)
        case HardSwish.TYPE_NAME:
            return HardSwish(**layer_params)
        case ReLU6.TYPE_NAME:
            return ReLU6(**layer_params)
        case PostActivation.TYPE_NAME:
            return PostActivation(**layer_params)
        
    raise NotImplementedError(f'Layer type {layer_type} not implemented')
