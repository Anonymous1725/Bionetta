from typing import List, Dict, Any


def check_layers_with_activation(
    layers: List[Dict[str, Any]],
    activation_layer_typenames: List[str]
):
    for layer in layers:
        if 'activation' in layer or layer['type'] == "VerifyDist":
            return True
        
        for l in activation_layer_typenames:
            if layer['type'] == l:
                return True
    return False


def make_rust_loader(key, val, type) -> None:
    shape = val.shape
    iterators = 'ijkl'
    it = dict()
    used_iterators = ''

    for i in shape:
        it[iterators[0]] = i
        used_iterators += iterators[0]
        iterators = iterators[1:]
    dims = ''
    for i in reversed(shape):
        dims += f';{i}]'
    brackets = '[' * len(shape)


    code = f"pub fn get_{key}(inp: &{brackets}{type}{dims}) -> {brackets}Int256{dims}\n" + '{\n'
    code += f"\tlet mut out = {brackets}Int256::ZERO{dims};\n"

    for level, i in enumerate(used_iterators, start=1):
        code += '\t' * level
        code += f'for {i} in 0..{it[i]}' + ' {\n'

    t = ''
    for i in used_iterators:
        t += f'[{i}]' 

    code += '\t' * level
    if type == '&str':
        code += f'out{t} = Int256::from_str_radix(inp{t}, 10).unwrap();\n'
    else:
        code += f'out{t} = Int256::from(inp{t});\n'

    for i in used_iterators:
        level -= 1
        code += '\t' * level
        code += '}\n'

    code += '\tout\n}\n\n'
    return code


def get_comp_params(layer_specification: Dict[str, Any], param_list) -> str:
    res = []
    for param in param_list:
        res.append(str(layer_specification[param.lower()]))
    return ','.join(res)