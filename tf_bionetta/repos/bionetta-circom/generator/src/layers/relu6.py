"""
Module for handling the ReLU6 activation function
"""

from pathlib import Path
from src.circom_layer import CircomLayer
from src.utils import(
    Consts,
    Groth16,
    UltraGroth,
)


class ReLU6(CircomLayer):
    TYPE_NAME = 'ReLU6'


    def generate_code(self) -> str:
        if isinstance(Consts.PROVING_BACKEND, UltraGroth):
            last_param = "CHUNK_SIZE"
        elif isinstance(Consts.PROVING_BACKEND, Groth16):
            last_param = None
        else:
            Consts.log_error("Unknown proving backend in ReLU6 layer.")

        input = self.get_input()
        comp_params = self.layer_specification['input_shape'].copy()
        
        # Maybe delete later
        if len(comp_params) == 3:
            templ = 'TensorReLU6withCutPrecision'
        elif len(comp_params) == 1:
            templ = 'VectorReLU6withCutPrecision'
        else:
            templ = ''

        if last_param is not None:
            comp_params += ['p', str(self.precision_multiplicity_in)+'*p', last_param]
        else: 
            comp_params += ['p', str(self.precision_multiplicity_in)+'*p']
        comp_params = [str(i) for i in comp_params]
        self.precision_multiplicity_out = 1

        if isinstance(Consts.PROVING_BACKEND, UltraGroth):
            Consts.log_error("Currently UltraGroth doesn't support ReLU6.")
            templ = 'VectorLookupReLU6'
        
        return f"""
    component layer{self.layer_num}Comp = {templ}({','.join(comp_params)});
    layer{self.layer_num}Comp.inp <== {input};
"""


    def write_params(self, weights_json, circom_path: Path, rust_path: Path) -> None:
        pass
