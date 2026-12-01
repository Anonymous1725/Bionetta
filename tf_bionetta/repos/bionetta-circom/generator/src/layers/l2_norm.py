"""
Module for handling the L2UnitNormalization layer that divides the neuron vector
by its L2 norm, resulting in the unit-normalized vector.
"""
from pathlib import Path

from src.circom_layer import CircomLayer
from src.utils import(
    Consts,
    Groth16,
    UltraGroth
)


class L2UnitNormalization(CircomLayer):
    TYPE_NAME = 'L2UnitNormalization'

    
    def out_shape(self):
        return self.layer_specification['input_shape']


    def generate_code(self) -> str:
        input = self.get_input()
        comp_params = [str(self.layer_specification['input_shape']), 'p']

        # Сut to 1 + multiplication by a fraction
        self.precision_multiplicity_out = 2

        code = ""
        prev_layer_name = f"CutPrecFor{self.layer_num}Layer"
        if self.precision_multiplicity_in == 1:
            prev_layer_name = f"layer{self.layer_num-1}Comp"

        elif isinstance(Consts.PROVING_BACKEND, UltraGroth):
            comp_params[-1] = "CHUNK_SIZE*" + comp_params[-1]
            code += f"""
    component CutPrecFor{self.layer_num}Layer = FloatVectorLookupCutPrecision({self.layer_specification['input_shape']},p,{self.precision_multiplicity_in}*p,CHUNK_SIZE);
    CutPrecFor{self.layer_num}Layer.inp <== {input};
"""

        elif isinstance(Consts.PROVING_BACKEND, Groth16):
            code += f"""
    component CutPrecFor{self.layer_num}Layer = FloatVectorCutPrecision({self.layer_specification['input_shape']},p,{self.precision_multiplicity_in}*p);
    CutPrecFor{self.layer_num}Layer.inp <== {input};
"""
        
        else:
            Consts.log_error("Unknown proving backend in L2UnitNormalization layer")


        code += f"""
    component layer{self.layer_num}Comp = L2UnitNormalization({','.join(comp_params)});
    layer{self.layer_num}Comp.inp <== {prev_layer_name}.out;
"""
        return code


    # Plug for working with weights
    def write_params(self, weights_json, circom_path: Path, rust_path: Path) -> None:
        pass