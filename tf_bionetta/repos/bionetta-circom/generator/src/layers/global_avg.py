"""
Module for the Keras API GlobalAveragePooling2D layer.
"""
from typing import List

from src.circom_layer import CircomLayer
from src.utils import(
    Consts,
    Groth16,
    UltraGroth,
    get_comp_params
)


class GlobalAveragePooling2D(CircomLayer):
    TYPE_NAME = 'GlobalAveragePooling2D'

    TEMPLATES_PARAMETERS: List[str] = [
        'LENGTH',
        'CHANNELS'
    ]


    def generate_code(self) -> str:
        input = self.get_input()
        comp_params = get_comp_params(self.layer_specification, GlobalAveragePooling2D.TEMPLATES_PARAMETERS) + ',p '

        if isinstance(Consts.PROVING_BACKEND, UltraGroth):
            comp_params += '* CHUNK_SIZE'
        elif isinstance(Consts.PROVING_BACKEND, Groth16):
            pass
        else:
            Consts.log_error("Unknown proving backend in GlobalAveragePooling2D layer")
            return ""

        # Multiplying by 1/size, which needs precision
        self.precision_multiplicity_out = self.precision_multiplicity_in + 1

        return f"""
    component layer{self.layer_num}Comp = GlobalAveragePooling2D({comp_params});
    layer{self.layer_num}Comp.inp <== {input};
"""


    # Implement but not used
    def write_params(self, weights_json, circom_path: str, rust_path: str) -> None:
        pass