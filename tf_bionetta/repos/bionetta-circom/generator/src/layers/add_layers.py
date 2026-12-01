"""
File for processing the Keras API Add Layer
"""

from typing import Dict, List

from src.circom_layer import CircomLayer
from src.weights import Weights


class TensorAdd(CircomLayer):
    """
    Class for handling Keras API Add layer
    """

    TYPE_NAME = 'TensorAdd'


    # First value in tuple is number of layer, starting from ind=1, the second is out_precision_multiplicity
    def set_other_layers_info(self, info: Dict[str, List[int]]):
        
        # Extract layer name and then number of that layer
        self.inputs = [info[str.split(inp, '/')[0]] for inp in self.layer_specification['input']]

        compare = self.inputs[0][1] - self.inputs[1][1]
        width, _, channels = self.layer_specification['input_shape']

        weights_prec = Weights.get_weights_prec(self.base_precision)
        code = lambda ind: f'''
    component precIncrLayer{self.inputs[ind][0]} = PrecisionIncr({width},{channels},{abs(compare) * weights_prec});
    precIncrLayer{self.inputs[ind][0]}.inp <== layer{self.inputs[ind][0]}Comp.out;
'''
        self.first_layer_name = f"layer{self.inputs[0][0]}Comp.out"
        self.second_layer_name = f"layer{self.inputs[1][0]}Comp.out"

        # If first layer precision multiplicity less than second
        if compare < 0:
            ind = 0
            self.code = code(ind)
            self.first_layer_name = f"precIncrLayer{self.inputs[ind][0]}.out"

        # If first layer precision multiplicity greater then second
        elif compare > 0:
            ind = 1
            self.code = code(ind)
            self.second_layer_name = f"precIncrLayer{self.inputs[ind][0]}.out"
        
        # Otherwise
        else:
            self.code = ''


    def generate_code(self) -> str:
        
        # Shape doesn't change
        comp_params = [str(i) for i in self.layer_specification['input_shape']]
        
        # Precision doesn't change
        self.precision_multiplicity_out = self.precision_multiplicity_in

        return self.code + f'''
    component layer{self.layer_num}Comp = TensorAdd({','.join(comp_params)});
    layer{self.layer_num}Comp.in1 <== {self.first_layer_name};
    layer{self.layer_num}Comp.in2 <== {self.second_layer_name};
'''
