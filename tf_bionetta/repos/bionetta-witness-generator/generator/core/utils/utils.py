import json
import re
import subprocess
import os
import psutil
from pathlib import Path


def write_file(code, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    print(f"Rust file successfully written to {path}")


def load_json(file: Path):
    with open(file, "r", encoding="utf-8") as file:
        data = json.load(file)
    return data


def to_camel_case(string: str):
    return ''.join(word.capitalize() for word in str(string).split('_'))


def obtain_available_ram_in_the_system() -> int:
    return int(psutil.virtual_memory().total // (1024**2) * 0.9)


class R1CSHeader:
    def __init__(self, nWires: int, nPubOut: int, nPubIn: int, nPrvIn: int, nLabels: int, mConstraints: int):
        self.nWires = nWires
        self.nPubOut = nPubOut
        self.nPubIn = nPubIn
        self.nPrvIn = nPrvIn
        self.nLabels = nLabels
        self.mConstraints = mConstraints
    

    def __str__(self) -> str:
        return (
            f"R1CSHeader:\n"
            f"  Wires      : {self.nWires}\n"
            f"  Public Out : {self.nPubOut}\n"
            f"  Public In  : {self.nPubIn}\n"
            f"  Private In : {self.nPrvIn}\n"
            f"  Labels     : {self.nLabels}\n"
            f"  Constraints: {self.mConstraints}"
        )


def get_r1cs_info(r1cs_file: Path) -> R1CSHeader:
    env = os.environ.copy()
    env["NODE_OPTIONS"] = f"--max_old-space-size={obtain_available_ram_in_the_system()}"

    result = subprocess.run(
        ["snarkjs", "r1cs", "info", r1cs_file],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )

    # Example of r1cs info output:
    # [INFO]  snarkJS: Curve: bn-128
    # [INFO]  snarkJS: # of Wires: 101
    # [INFO]  snarkJS: # of Constraints: 102
    # [INFO]  snarkJS: # of Private Inputs: 103
    # [INFO]  snarkJS: # of Public Inputs: 104
    # [INFO]  snarkJS: # of Labels: 105
    # [INFO]  snarkJS: # of Outputs: 2

    # Regex to extract key-value pairs from "[INFO] ..."
    pattern = re.compile(r"# of ([\w\s]+): (\d+)")
    r1cs_info = {match[0]: int(match[1]) for match in pattern.findall(result.stdout)}
    return R1CSHeader(
        nWires=r1cs_info['Wires'],
        nPubOut=r1cs_info['Outputs'],
        nPubIn=r1cs_info['Public Inputs'],
        nPrvIn=r1cs_info['Private Inputs'],
        nLabels=r1cs_info['Labels'],
        mConstraints=r1cs_info['Constraints'],
    )


# Outer function for bionetta
def get_number_of_constraints(r1cs_file: Path) -> int:
    # To prevent bug with partially initialized module
    from .consts import Consts
    from .backend_enums import(
        Groth16,
        UltraGroth
    )

    constraints = get_r1cs_info(r1cs_file).mConstraints
    if isinstance(Consts.PROVING_BACKEND, Groth16):
        return constraints
    elif isinstance(Consts.PROVING_BACKEND, UltraGroth):
        return constraints + Consts.CHUNKS_TOTAL + 2 * Consts.LOOKUP_SIZE
    else:
        raise NotImplementedError("Unknown proving backend")