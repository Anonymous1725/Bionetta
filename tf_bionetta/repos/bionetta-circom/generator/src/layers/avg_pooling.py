"""
Class for handling Keras API AveragePooling2D layer
"""

from src.circom_layer import CircomLayer


class AveragePooling2D(CircomLayer):
    """
    Class for handling Keras API AveragePooling2D layer
    """
    
    TYPE_NAME = 'AveragePooling2D'
    
    
    def out_shape(self) -> str:
        out_shape = [f'[{size}]' for size in self.layer_specification['out_shape']]
        return "".join(out_shape)


    def generate_code(self) -> str:
        input = self.get_input()

        width, height, channels = self.layer_specification['out_shape']
        comp_params = (str(width*2), str(height*2), str(channels))

        if self.layer_specification['func'] == 'Avg':
            # Multiplying by average, thus the precision multiplicity rises by 1
            self.precision_multiplicity_out = self.precision_multiplicity_in + 1
            templ = "AveragePooling2D"
            comp_params = comp_params + tuple('p',)
            
        elif self.layer_specification['func'] == 'Sum':
            # Just adding, no precision changes
            self.precision_multiplicity_out = self.precision_multiplicity_in
            templ = "SumPooling2D"            

        return f'''
    component layer{self.layer_num}Comp = {templ}({','.join(comp_params)});
    layer{self.layer_num}Comp.inp <== {input};
'''
    

    def write_params(self, weights_json, circom_path: str, rust_path: str) -> None:
        """
        Write params to circom and rust files
        """
        
        pass
