from core.rust_layers import RustLayer
from core.utils import Consts
from core.utils.backend_enums import(
    Groth16,
    UltraGroth
)


class VerifyDist(RustLayer):
    TYPE_NAME = 'VerifyDist'
    
    RUST_CRATE = 'verify_dist::verify_dist'
    RUST_STRUCT_NAMES = ['VerifyDist']
    RUST_MACRO = ['MacroFloatVectorLookupCutPrecision']


    def create_alias(self) -> str:
        self.additional_alias = "LastCutAlias"
        code = f"type {self.additional_alias} = "

        if isinstance(Consts.PROVING_BACKEND, UltraGroth):
            code += f"""MacroFloatVectorLookupCutPrecision!(
            {self.layer_specification['length_in']},
            P,
            {Consts.LAYERS_MULTIPLICITY[self.layer_num-1][-1]},
            CHUNK_SIZE);""".replace('\n', '').replace(' ', '') + "\n"
        elif isinstance(Consts.PROVING_BACKEND, Groth16):
            code += f"FloatVectorCutPrecision<{self.layer_specification['length_in']},P,{Consts.LAYERS_MULTIPLICITY[self.layer_num-1][-1]}>;\n"
        else:
            print("Unknown proving backend in VerifyDist layer")
            return ""

        code += f"type {self.layer_alias} = {VerifyDist.RUST_STRUCT_NAMES[0]}<{self.layer_specification['length_in']}>;\n"
        return code


    def declaration(self) -> str:
        self.additional_name = "lastCut"
        code = ""

        if isinstance(Consts.PROVING_BACKEND, UltraGroth):
            code += "    #[chunk_extractor]\n"
        
        code += f"    pub {self.additional_name}: {self.additional_alias},\n"
        code += f"    pub verifier: {self.layer_alias},\n"
        return code


    def initialization(self) -> str:
        code  = f"        {self.additional_alias}::process({self.input}, &mut layer.{self.additional_name});\n"
        code += f"        {self.layer_alias}::process(layer.{self.additional_name}.out, inp.features.into(), inp.threshold, &mut layer.verifier);\n"
        
        if not Consts.CALCULATE_CONSTRAINTS:
            return code
        
        code += f'''        let temp = {self.additional_alias}::constraints();
        println!("{self.additional_alias} constraints: {{temp}}");
        constraints += temp;

        let temp = {self.layer_alias}::constraints();
        println!("{self.layer_alias} constraints: {{temp}}");
        constraints += temp;
'''
        return code


    def new_precision_multiplicity(self, prec_mul) -> int:
        return prec_mul
