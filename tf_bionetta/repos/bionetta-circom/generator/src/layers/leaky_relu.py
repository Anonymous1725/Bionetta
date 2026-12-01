"""
Module for handling the LeakyReLU activation, defined as:

`LeakyReLU(x) = max{x, alpha*x}` for `0.0 <= alpha < 1.0`
"""

from src.circom_layer import CircomLayer
from src.utils import(
    Consts,
    Groth16,
    UltraGroth
)


class LeakyReLU(CircomLayer):
    TYPE_NAME = 'LeakyReLU'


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
            last_param = str(self.layer_specification['shift'])
            if len(comp_params) == 3:
                templ = f'TensorLeakyReLUwithCutPrecision'
            elif len(comp_params) == 1:
                templ = f'VectorLeakyReLUwithCutPrecision'
        else:
            Consts.log_error("Unknown proving backend in LeakyReLU layer.")

        comp_params += ['p', str(self.precision_multiplicity_in)+'*p', last_param]
        comp_params = [str(i) for i in comp_params]
        self.precision_multiplicity_out = 1

        # TODO: Need to test
        if isinstance(Consts.PROVING_BACKEND, Groth16) or isinstance(Consts.PROVING_BACKEND, UltraGroth):
            return f"""
    component layer{self.layer_num}Comp = {templ}({','.join(comp_params)});
    layer{self.layer_num}Comp.inp <== {input};
"""
        else:
            Consts.log_error("Unknown proving backend in LeakyReLU layer")


    def write_params(self, weights_json, circom_path: str, rust_path: str) -> None:
        """
        Write params to circom and rust files
        """
        
        pass # No params to write for LeakyReLU, but need function
    