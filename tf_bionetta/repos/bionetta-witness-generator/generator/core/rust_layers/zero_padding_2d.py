from core.rust_layers import RustLayer


class ZeroPadding2D(RustLayer):
    TYPE_NAME = 'ZeroPadding2D'

    RUST_CRATE = 'layers::add_padding'
    RUST_STRUCT_NAMES = ['AddPadding']
    RUST_MACRO = ['MacroAddPadding']


    def create_alias(self):
        width, height, channels = self.layer_specification['input_shape']

        code = f"type {self.layer_alias} = "
        code += f"""{ZeroPadding2D.RUST_MACRO[0]}!(
        {width},
        {height},
        {channels},
        {self.layer_specification['left_pad']},
        {self.layer_specification['top_pad']},
        {self.layer_specification['right_pad']},
        {self.layer_specification['bottom_pad']}
        );""".replace('\n', '').replace(' ', '') + "\n"
        return code


    def initialization(self):
        return f"        {self.layer_alias}::process({self.input}, &mut {self.layer_last_arg});\n"


    def new_precision_multiplicity(self, prec_mul) -> int:
        return prec_mul
