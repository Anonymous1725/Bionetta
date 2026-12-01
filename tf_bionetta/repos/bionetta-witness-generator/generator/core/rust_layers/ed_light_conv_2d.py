import sys

from core.rust_layers import RustLayer
from core.utils import Consts
from core.utils.backend_enums import(
    UltraGroth,
    Groth16
)


class EDLightConv2D(RustLayer):
    TYPE_NAME = 'EDLightConv2D'
    
    RUST_CRATE = 'layers::ed_light_conv2d'
    RUST_STRUCT_NAMES = ['EDLightConv2D']
    RUST_MACRO = ['MacroEDLightConv2D']


    def _gen_ed_light(self, activation: str, shift: str | None) -> str:
        return f"""{EDLightConv2D.RUST_MACRO[0]}!(
        "{activation}",
        "batch",
        {self.layer_specification['length_in']},
        {self.layer_specification['channels_in']},
        {self.layer_specification['filter_in']},
        {self.layer_specification['filter_out']},
        {self.layer_specification['hidden_size']},
        {self.layer_specification['channels_out']},
        P,
        {str(Consts.LAYERS_MULTIPLICITY[self.layer_num-1][-1]).replace('{', '(').replace('}', ')')}
        {"" if shift is None else ',' + str(shift)})""".replace('\n', '').replace(' ', '')


    def create_alias(self):
        code = f"type {self.layer_alias} = "

        shift = None
        if isinstance(Consts.PROVING_BACKEND, UltraGroth):
            activation = "LookupReLU"
            shift = 'CHUNK_SIZE'
        elif isinstance(Consts.PROVING_BACKEND, Groth16):
            activation = self.layer_specification['activation']
            if activation['name'] == "ReLU":
                # Otherwise not working
                activation['name'] = 'LeakyReLU'
                shift = "FIELD_BITS"
            elif activation['name'] == "LeakyReLU":
                shift = activation['shift']
            activation = activation['name']

        else:
            print("Unknown ProvingBackend in EDLightConv2D")
            return ""

        return code + self._gen_ed_light(activation, shift) + ";\n"
    

    def declaration(self):
        if isinstance(Consts.PROVING_BACKEND, UltraGroth):
            return "    #[chunk_extractor]\n" + super().declaration()
    
        return super().declaration()


    def initialization(self):
        rust_code = f"        {self.layer_alias}::process(\n"
        rust_code += f"            {self.input},\n"

        for ending in ("W1", "W2", "b1", "b2", "multiplier1", "multiplier2", "adder1", "adder2"):
            const_name = f"{self.layer_specification['name']}_{ending}"
            rust_code += f"            &{const_name},\n"
            
        rust_code += f"            &mut {self.layer_last_arg}\n        );\n"
        return rust_code


    # 3 with BatchNorm otherwise 2
    def new_precision_multiplicity(self, _) -> int:
        return 3


