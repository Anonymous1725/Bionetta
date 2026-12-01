"""
Module for handling the HardSigmoid activation function
"""

from pathlib import Path
from src.circom_layer import CircomLayer
from src.utils import(
    Consts,
    Groth16,
    UltraGroth,
)


class HardSigmoid(CircomLayer):
    TYPE_NAME = 'HardSigmoid'


    def generate_code(self) -> str:
        if isinstance(Consts.PROVING_BACKEND, UltraGroth):
            last_param = "CHUNK_SIZE"
        elif isinstance(Consts.PROVING_BACKEND, Groth16):
            last_param = None
        else:
            Consts.log_error("Unknown proving backend in HardSigmoid layer.")

        input = self.get_input()
        comp_params = self.layer_specification['input_shape']
        
        if len(comp_params) == 3:
            templ = 'TensorHardSigmoidwithCutPrecision'
        elif len(comp_params) == 1:
            templ = 'VectorHardSigmoidwithCutPrecision'
        else:
            templ = ''

        if last_param is not None:
            comp_params += ['p', str(self.precision_multiplicity_in)+'*p', last_param]
        else: 
            comp_params += ['p', str(self.precision_multiplicity_in)+'*p']
        comp_params = [str(i) for i in comp_params]
        self.precision_multiplicity_out = 1

        if isinstance(Consts.PROVING_BACKEND, UltraGroth):
            Consts.log_error("Currently UltraGroth doesn't support HardSigmoid")
            templ = 'VectorLookupHardSigmoid'
        
        return f"""
    component layer{self.layer_num}Comp = {templ}({','.join(comp_params)});
    layer{self.layer_num}Comp.inp <== {input};
"""


    def write_params(self, weights_json, circom_path: Path, rust_path: Path) -> None:
        pass
