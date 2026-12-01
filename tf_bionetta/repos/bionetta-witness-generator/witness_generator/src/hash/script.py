import re

def convert_hex_lines(file_path, file_path_2):
    with open(file_path, "r") as file:
        lines = file.readlines()

    hex_pattern = re.compile(r"^\s*0x[0-9A-Fa-f]+\s*$")  # Matches lines with hex numbers

    with open(file_path_2, "w") as file:
        for line in lines:
            if "0x" in line:
                hex_value = line.strip()  # Extract the hex number
                if "," in hex_value:
                    hex_value = hex_value[:-1]
                replacement = f'            "{hex_value}",\n'
                file.write(replacement)
            else:
                file.write(line)  # Write unchanged lines

# Example usage
file_path = "poseidonConstants.circom"  # Change to your file
file_path_2 = "constants_poseidon.rs"
convert_hex_lines(file_path, file_path_2)