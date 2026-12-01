from typing import Any, List
import platform
import subprocess
import sys
import os


def wrap_with_extern_c(filename):
    with open(filename, 'r') as f:
        lines = f.readlines()

    insert_index = None
    for i, line in enumerate(lines):
        if "typedef struct RoundOneOut" not in line:
            continue

        for j in range(i, len(lines)):
            if lines[j].strip().endswith("} RoundOneOut;"):
                insert_index = j + 1
                break
        break

    if insert_index is None:
        print("RoundOneOut structure could not be found.")
        return

    lines.insert(insert_index, '\n#ifdef __cplusplus\nextern "C" {\n#endif\n')
    lines.append('\n#ifdef __cplusplus\n}\n#endif\n')

    with open(filename, 'w') as f:
        f.writelines(lines)


def run_command(command: List[str]) -> Any:
    """
    Runs the specified command and prints the output or error message in a formatted way.
    
    Args:
        command (List[str]): The command to run.
        *args: Positional arguments to pass to the command.
        **kwargs: Keyword arguments to pass to the command.
    """
    
    try:
        result = subprocess.run(command, check=True, text=True, capture_output=True)
        output = result.stdout.strip()
        if len(output) > 0:
            print(output)
        return result
    
    except subprocess.CalledProcessError as e:
        print(e.stderr.strip())
        raise

def get_system() -> str:
    """
    Returns the system name.
    """
    
    os_name = platform.system()
    arch = platform.machine()

    if os_name == "Linux":
        system = "x86_64-unknown-linux-gnu" if arch == "x86_64" else "aarch64-unknown-linux-gnu"
    elif os_name == "Darwin":
        system = "aarch64-apple-darwin" if arch == "arm64" else "x86_64-apple-darwin"
    else:
        raise Exception("Unsupported OS")
    
    return system


def main():
    system = get_system()
    header_name = "lib_rs.h"

    os.chdir("test")

    print(f"rustup target add {system}")
    run_command(["rustup", "target", "add", system])

    print(f"cargo build -p test --release --target {system} --lib")
    run_command(["cargo", "build", "--release", "--target", system, "--lib"])

    print("cargo install cbindgen")
    run_command(["cargo", "install", "cbindgen"])

    print(f"cbindgen --lang c --output {header_name}")
    run_command(["cbindgen", "--lang", "c", "--output", header_name])

    print(f"Wrap with extern C file {header_name}")
    wrap_with_extern_c(header_name)

    os.chdir('..')

    if len(sys.argv) == 2 and sys.argv[1] == "cpp-compile":
        print(f"g++ main.cpp -o executable target/{system}/release/libtest.a -lm")
        run_command(["g++", "main.cpp", "-o", "executable", f"target/{system}/release/libtest.a", "-lm"])
    

if __name__ == "__main__":
    main()
