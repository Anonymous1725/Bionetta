from src.utils import(
    Consts,
    UltraGroth,
    Groth16
)
from src.circom_layer import CircomLayer


class PostActivation(CircomLayer):
    TYPE_NAME: str = 'PostActivation'


    def generate_code(self, shape, last_param = None) -> str:
        comp_params = shape.copy()
        if isinstance(Consts.PROVING_BACKEND, UltraGroth):
            last_param = "CHUNK_SIZE"
            if len(comp_params) == 3:
                templ = f'TensorLookup{self.name}'
            elif len(comp_params) == 1:
                templ = f'VectorLookup{self.name}'
        elif isinstance(Consts.PROVING_BACKEND, Groth16):
            if len(comp_params) == 3:
                templ = f'Tensor{self.name}withCutPrecision'
            elif len(comp_params) == 1:
                templ = f'Vector{self.name}withCutPrecision'
        else:
            Consts.log_error("Unknown proving backend in PostActivation layer.")
        
        if last_param is not None:
            comp_params += ['p', str(self.precision_multiplicity_in)+'*p', last_param]
        else: 
            comp_params += ['p', str(self.precision_multiplicity_in)+'*p']
        comp_params = [str(i) for i in comp_params]
        self.precision_multiplicity_out = 1

        return f"""
    component layer{self.layer_num}Comp = {templ}({','.join(comp_params)});
    layer{self.layer_num}Comp.inp <== layer{self.layer_num}Activationless.out;
"""
