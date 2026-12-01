from core.rust_layers import RustLayer
from core.utils import Consts
from core.utils.backend_enums import UltraGroth


class GlobalAveragePooling2D(RustLayer):
    TYPE_NAME = 'GlobalAveragePooling2D'

    RUST_CRATE = 'layers::global_avg2d'
    RUST_STRUCT_NAMES = ['GlobalAveragePooling2D']


    def create_alias(self):
        lowest_prec = 'P'
        if isinstance(Consts.PROVING_BACKEND, UltraGroth):
            lowest_prec = f'{{CHUNK_SIZE*{lowest_prec}}}'

        code = f"type {self.layer_alias} = "
        code += f"""{GlobalAveragePooling2D.RUST_STRUCT_NAMES[0]}<
        {self.layer_specification['length']},
        {self.layer_specification['channels']},
        {lowest_prec},
        {self.layer_specification['length'] ** 2}>;""".replace('\n', '').replace(' ', '') + "\n"
        return code


    def initialization(self):
        return f"        {self.layer_alias}::process({self.input}, &mut {self.layer_last_arg});\n"


    def new_precision_multiplicity(self, prec_mul) -> int:
        return prec_mul + 1
