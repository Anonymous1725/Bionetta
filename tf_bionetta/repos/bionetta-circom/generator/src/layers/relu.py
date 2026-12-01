"""
Module for handling the ReLU activation function
"""

from src.circom_layer import CircomLayer
from src.utils import(
    Consts,
    Groth16,
    UltraGroth,
)


class ReLU(CircomLayer):
    TYPE_NAME = 'ReLU'


    def generate_code(self) -> str:
        input = self.get_input()
        comp_params = self.layer_specification['input_shape'].copy()
        
        if isinstance(Consts.PROVING_BACKEND, UltraGroth):
            last_param = "CHUNK_SIZE"
            if len(comp_params) == 3:
                templ = 'TensorLookupReLU'
            elif len(comp_params) == 1:
                templ = 'VectorLookupReLU'
        elif isinstance(Consts.PROVING_BACKEND, Groth16):
            last_param = Consts.FIELD_BITS
            if len(comp_params) == 3:
                templ = f'TensorReLUwithCutPrecision'
            elif len(comp_params) == 1:
                templ = f'VectorReLUwithCutPrecision'
        else:
            Consts.log_error("Unknown proving backend in ReLU layer.")

        comp_params += ['p', str(self.precision_multiplicity_in)+'*p', last_param]
        comp_params = [str(i) for i in comp_params]
        self.precision_multiplicity_out = 1

        return f"""
    component layer{self.layer_num}Comp = {templ}({','.join(comp_params)});
    layer{self.layer_num}Comp.inp <== {input};
"""
