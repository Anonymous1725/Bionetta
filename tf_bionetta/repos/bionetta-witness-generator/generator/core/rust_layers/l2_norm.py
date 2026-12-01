from core.rust_layers import RustLayer
from core.utils import Consts
from core.utils.backend_enums import(
    Groth16,
    UltraGroth
)


class L2UnitNormalization(RustLayer):
    TYPE_NAME = 'L2UnitNormalization'

    RUST_CRATE = 'layers::l2_unit_normalization'
    RUST_STRUCT_NAMES = ['L2UnitNormalization']
    RUST_MACRO = ['MacroFloatVectorLookupCutPrecision']


    # NOTE: Maybe get an unnecessary alias block
    def create_alias(self):
        code = ""
        lowest_prec = 'P'
        prev_prec = Consts.LAYERS_MULTIPLICITY[self.layer_num-1][-1]

        # To prevent cut precision after post_activation layer or unnecessary cut precision
        self.need_cut_prec = prev_prec != lowest_prec

        if self.need_cut_prec:
            self.additional_alias = f"CutPrecFor{self.layer_num}LayerAlias"
            code = f"type {self.additional_alias} = "

            if isinstance(Consts.PROVING_BACKEND, UltraGroth):
                lowest_prec = f'{{(CHUNK_SIZE*{lowest_prec}) as u8}}'

                code += f"""{L2UnitNormalization.RUST_MACRO[0]}!(
                {self.layer_specification['input_shape']},
                P,
                {Consts.LAYERS_MULTIPLICITY[self.layer_num-1][-1]},
                CHUNK_SIZE);""".replace('\n', '').replace(' ', '') + '\n'
            elif isinstance(Consts.PROVING_BACKEND, Groth16):
                code += f"FloatVectorCutPrecision<{self.layer_specification['input_shape']},{lowest_prec},{prev_prec}>;\n"
                lowest_prec = f'{{{lowest_prec} as u8}}'
            else:
                print("Unknown proving backend in L2UnitNormalization layer")
        else:
            lowest_prec = f'{{{lowest_prec} as u8}}'

        code += f"type {self.layer_alias} = {L2UnitNormalization.RUST_STRUCT_NAMES[0]}<{self.layer_specification['input_shape']},{lowest_prec}>;\n"
        return code


    def declaration(self):
        code = ""
        if self.need_cut_prec:
            self.additional_name = f"CutPrecFor{self.layer_num}Layer"

            if isinstance(Consts.PROVING_BACKEND, UltraGroth):
                code +=  "    #[chunk_extractor]\n"
            
            code += f"    pub {self.additional_name}: {self.additional_alias},\n"

        code += super().declaration()
        return code


    def initialization(self):
        code = ""
        prev_input = self.input
        if self.need_cut_prec:
            code += f"        {self.additional_alias}::process({self.input}, &mut layer.{self.additional_name});\n"
            prev_input = f"layer.{self.additional_name}.out"
        
        if Consts.CALCULATE_CONSTRAINTS:
            code += f'''        let temp = {self.additional_alias}::constraints();
        println!("{self.additional_alias} constraints: {{temp}}");
        constraints += temp;
'''

        code += f"        {self.layer_alias}::process({prev_input}, &mut {self.layer_last_arg});\n"
        return code


    # Cut to 1 before this then *2, so 1*2=2
    def new_precision_multiplicity(self, _) -> int:
        return 2
