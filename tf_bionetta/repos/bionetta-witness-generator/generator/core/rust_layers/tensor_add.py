from core.rust_layers import RustLayer
from core.utils import Consts
from core.utils.backend_enums import(
    Groth16,
    UltraGroth
)


class TensorAdd(RustLayer):
    TYPE_NAME = 'TensorAdd'
    
    RUST_CRATE = 'layers::tensor_add'
    RUST_STRUCT_NAMES = ['TensorAdd']

    
    def _create_prec_incr_layer(self, width, channels) -> str:
        prec_incr = lambda val, mult: \
            f'type {self.additional_alias} = PrecisionIncr<{width},{channels},{{{abs(val)} * {mult} as u8}}>;\n'

        if isinstance(Consts.PROVING_BACKEND, UltraGroth):
            return prec_incr(self.compare, '(CHUNK_SIZE * P)')
        elif isinstance(Consts.PROVING_BACKEND, UltraGroth):
            return prec_incr(self.compare, 'P')
        else:
            raise NotImplementedError("Unknown proving backend in TensorAdd layer")


    # Example of strings: ['P', '{22*P}']
    def _get_precision_multiplicity(self, precision: str) -> int:
        if precision == 'P':
            return 1
        return int(precision.split('*')[0][1:])


    def create_alias(self) -> str:
        self.compare = self.precision[0] - self.precision[1]
        
        height, width, channels = self.layer_specification['input_shape']
        code = ""

        num = self.layer_specification['input'][int(self.compare > 0)]
        self.additional_name  = f"precIncrLayer{num}"
        self.additional_alias = f"PrecIncrLayer{num}"

        if self.compare != 0:
            code += self._create_prec_incr_layer(width, channels)

        code += f"type {self.layer_alias} = {TensorAdd.RUST_STRUCT_NAMES[0]}<{height},{width},{channels}>;\n"
        return code


    def declaration(self):
        code = ""
        if self.compare != 0:
            code += f"    pub {self.additional_name}: {self.additional_alias},\n"

        code += super().declaration()
        return code


    def initialization(self):
        code = ""
        if self.compare < 0:
            code += f"        {self.additional_alias}::process({self.input[0]}, &mut layer.{self.additional_name});\n"
            self.input[0] = f"layer.{self.additional_name}.out"

        elif self.compare > 0:
            code += f"        {self.additional_alias}::process({self.input[1]}, &mut layer.{self.additional_name});\n"
            self.input[1] = f"layer.{self.additional_name}.out"

        code += f"        {self.layer_alias}::process({self.input[0]}, {self.input[1]}, &mut {self.layer_last_arg});\n"
        return code


    # Does not change
    def new_precision_multiplicity(self, prec_mul) -> int:
        return prec_mul
