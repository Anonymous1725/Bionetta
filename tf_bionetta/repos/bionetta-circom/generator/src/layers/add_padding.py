"""
File for processing the Keras API ZeroPadding2D
"""
from src.circom_layer import CircomLayer


class ZeroPadding2D(CircomLayer):
    """
    Class for handling Keras API Add layer
    """

    TYPE_NAME = 'ZeroPadding2D'


    def generate_code(self) -> str:
        input = self.get_input()
        
        # Shape doesn't change
        comp_params = [str(i) for i in self.layer_specification['input_shape']]

        for name in ("left_pad", "top_pad", "right_pad", "bottom_pad"):
            comp_params.append(str(self.layer_specification[name]))

        # Precision doesn't change
        self.precision_multiplicity_out = self.precision_multiplicity_in

        return f'''
    component layer{self.layer_num}Comp = AddPadding({','.join(comp_params)});
    layer{self.layer_num}Comp.inp <== {input};
'''

    def write_params(self, weights_json, circom_path: str, rust_path: str) -> None:
        """
        Write params to circom and rust files
        """
        
        pass