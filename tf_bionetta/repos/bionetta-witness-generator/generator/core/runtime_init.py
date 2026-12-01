from pathlib import Path
from typing import List, Dict, Any

from core.rust_layers import *
from core.rust_layer import RustLayer
from core.logging import VerboseMode
from core.utils import(
    Consts,
    ProvingBackend,
    UltraGroth,
    Groth16
)
from core.templates.rust_helper import(
    check_layers_with_activation,
    calculate_chunks_total
)


def _init_layers_multiplicity(layers_specifications: List[Dict[str, Any]]) -> List[int]:
    precision_multiplicity = 1
    layers_multiplicity: List[int] = [['P']]
    layer_name_ind: Dict[str, int] = dict()

    for num, layer_spec in enumerate(layers_specifications, start=1):
        layer_name_ind[layer_spec['name']] = num
        match layer_spec['type']:
            case ReLU.TYPE_NAME:
                # Make an analogy to the Circom code. The ReLU function is equivalent to the LeakyReLU function with a maximum shift of 254 bits.
                layer_spec['type'] = LeakyReLU.TYPE_NAME
                layer_spec['shift'] = "FIELD_BITS"
            case TensorAdd.TYPE_NAME:
                layer_spec['input'] = [layer_name_ind[elem.split('/')[0]] for elem in layer_spec['input']]

        layer = RustLayer.create_layer(
            layer_num=num,
            layer_specification=layer_spec
        )

        # TODO: Some problem here, can make many problems...
        precision_multiplicity = layer.new_precision_multiplicity(precision_multiplicity)
        if 'post_activation' in layers_specifications[num-1].keys():
            layers_multiplicity.append([f'{{{precision_multiplicity}*P}}', 'P'])
            precision_multiplicity = 1
        else:
            layers_multiplicity.append([f'{{{precision_multiplicity}*P}}'])
    return layers_multiplicity


def runtime_init(
    name: str,
    proving_backend: ProvingBackend,
    rust_project: Path,
    input_shape: List[int],
    layers_specifications: List[Dict[str, Any]],
    verbose: int | VerboseMode,
):
    # Must be in the beginning
    Consts._LAYER_REGISTRY = {cls.TYPE_NAME: cls for cls in RustLayer.__subclasses__()}
    Consts.LAYERS_SPECIFICATIONS = layers_specifications

    if isinstance(verbose, int):
        verbose = VerboseMode(verbose)
    assert isinstance(verbose, VerboseMode), 'Invalid verbose mode selected'

    if isinstance(proving_backend, UltraGroth):
        if check_layers_with_activation(layers_specifications):
            precision = proving_backend.precision_multiplicity
        else:
            proving_backend = ProvingBackend.GROTH16(proving_backend.limb_size * proving_backend.precision_multiplicity)
            precision = proving_backend.precision
    elif isinstance(proving_backend, Groth16):
        precision = proving_backend.precision
    else:
        raise ValueError("Unknown proving backend")

    layers_multiplicity = _init_layers_multiplicity(layers_specifications=layers_specifications)

    channels, height, width = input_shape
    if channels > height or channels > width:
        raise ValueError("Incorrect input shape inside json specification")

    last_layer = layers_specifications[-1]
    if last_layer['type'] == VerifyDist.TYPE_NAME:
        input_declaration = f"InputWthFeatures<{width},{height},{channels},{last_layer['length_in']}>"
    else:
        input_declaration = f"Input<{width},{height},{channels}>"

    Consts(
        name=name,
        proving_backend=proving_backend,
        chunks_total=lambda: calculate_chunks_total(layers_specifications),
        rust_project=rust_project,
        input_declaration=input_declaration,
        lowest_precision=precision,
        layers_multiplicity=layers_multiplicity,
        verbose=verbose,
    )

    if Consts.VERBOSE == VerboseMode.DEBUG:
        Consts.LOGGER.info(f"Number of layers {len(layers_multiplicity)}")
        Consts.LOGGER.info(f"Precision {precision}")
        Consts.LOGGER.info("layers multiplicity", layers_multiplicity)
