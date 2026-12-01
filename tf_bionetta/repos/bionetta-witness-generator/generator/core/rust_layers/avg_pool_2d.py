from core.rust_layers import RustLayer
from core.utils import Consts


class AveragePooling2D(RustLayer):
    TYPE_NAME = 'AveragePooling2D'
    
    RUST_CRATE = 'layers::avg_pool2d'
    RUST_STRUCT_NAMES = ['AveragePooling2D']
    RUST_MACRO = ['MacroAveragePooling2D']


    def create_alias(self):
        width, height, channels = self.layer_specification['out_shape']

        code = f"type {self.layer_alias} = "
        code += f"""{AveragePooling2D.RUST_MACRO[0]}!(
        {2 * width},
        {2 * height},
        {channels},
        P
        );""".replace('\n', '').replace(' ', '') + "\n"
        return code


    def initialization(self):
        return f"        {self.layer_alias}::process({self.input}, &mut {self.layer_last_arg});\n"


    def new_precision_multiplicity(self, prec_mul) -> int:
        return prec_mul + 1
