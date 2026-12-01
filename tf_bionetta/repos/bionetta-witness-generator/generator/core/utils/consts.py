from pathlib import Path
from typing import TYPE_CHECKING, Callable, List, Dict, Any

from core.utils import to_camel_case
from core.logging import(
    VerboseMode,
    create_logger
)
from core.utils.backend_enums import(
    ProvingBackend,
    UltraGroth
)

if TYPE_CHECKING:
    from core.rust_layer import RustLayer


class Consts:
    def __init__(
        self,
        name: str,
        proving_backend: ProvingBackend,
        chunks_total: Callable[[List[Dict[str, Any]]], int],
        rust_project: Path,
        input_declaration: str,
        lowest_precision: int,
        layers_multiplicity: List[int],
        verbose: int | VerboseMode,
    ):
        Consts.VERBOSE = verbose
        Consts.LOGGER = create_logger(verbose)

        Consts.CURR_NN = name
        Consts.PROVING_BACKEND = proving_backend
        Consts.WEIGHTS_PATH = f"{rust_project}/src/weights/{name}.rs"
        Consts.OUTPUT_PATH = f"{rust_project}/src/architecture/{name}.rs"

        Consts.STRUCT_NAME = to_camel_case(name)
        Consts.WEIGHTS = Consts.WEIGHTS_PATH.split('/')[-1][:-3]

        Consts.LOWEST_PRECISION: int = lowest_precision
        Consts.LAYERS_MULTIPLICITY: List[List[str]] = layers_multiplicity
        Consts.INPUT_DECLARATION = input_declaration

        Consts.CALCULATE_CONSTRAINTS = False  # Need to get from bionetta repo

        if isinstance(proving_backend, UltraGroth):
            Consts.LOOKUP_SIZE: int = 1 << proving_backend.limb_size
            Consts.CHUNK_FOR_NUM: int = 253 // proving_backend.limb_size
            Consts.CHUNKS_TOTAL = chunks_total() * Consts.CHUNK_FOR_NUM


    @staticmethod
    def get_layer_class_by_type(type_name: str) -> "RustLayer":
        try:
            return Consts._LAYER_REGISTRY[type_name]
        except KeyError:
            raise ValueError(f"Unknown layer type: {type_name}")
