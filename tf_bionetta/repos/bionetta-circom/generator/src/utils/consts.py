from typing import Dict, List, Any

from src.utils.backend_enums import ProvingBackend
from src.logging import(
    VerboseMode,
    create_logger
)


class Consts:
    def __init__(
        self,
        proving_backend: ProvingBackend,
        verbose: VerboseMode,
        layer_specs: List[Dict[str, Any]],
    ):
        Consts.FIELD_BITS = 254
        Consts.PROVING_BACKEND = proving_backend
        Consts.LAYER_SPECS = layer_specs

        Consts.VERBOSE = verbose
        Consts.LOGGER = create_logger(verbose)
        Consts.CORRECT_GENERATION = True


    @staticmethod
    def log_error(text: str) -> None:
        Consts.CORRECT_GENERATION = False
        Consts.LOGGER.error(text)
