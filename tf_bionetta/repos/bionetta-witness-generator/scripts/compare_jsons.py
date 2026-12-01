import json
import sys

def compare_json_arrays(file1, file2):
    with open(file1, 'r', encoding='utf-8') as f1, open(file2, 'r', encoding='utf-8') as f2:
        try:
            arr1 = json.load(f1)
            arr2 = json.load(f2)
        except json.JSONDecodeError as e:
            print(f"JSON decoding error: {e}")
            return
    
    if not isinstance(arr1, list) or not isinstance(arr2, list):
        print("Error: Both JSON files must contain arrays.")
        return
    
    min_length = min(len(arr1), len(arr2))
    
    for i in range(min_length):
        if arr1[i] != arr2[i]:
            print(f"Difference at line {i + 1}:\nFile1: {arr1[i]}\nFile2: {arr2[i]}")
            return
    
    if len(arr1) != len(arr2):
        print(f"Arrays differ in length: File1 has {len(arr1)} items, File2 has {len(arr2)} items.")
    else:
        print("Arrays are identical.")

def main():
    file1 = sys.argv[1]
    file2 = sys.argv[2]
    compare_json_arrays(file1, file2)


if __name__ == "__main__":
    main()