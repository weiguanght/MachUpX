# Tests the __main__ script 

import subprocess as sp
import os
import json
import sys

input_file = "test/input_for_testing.json"

def test_main(numerical_configuration=None):
    # Tests the files are created properly

    # Alter input
    with open(input_file, 'r') as input_handle:
        input_dict = json.load(input_handle)

    # Propagate the regression matrix configuration to the actual CLI subprocess.
    if numerical_configuration:
        input_dict.setdefault("solver", {}).update(numerical_configuration)

    input_dict["run"] = {
        "solve_forces" : {},
        "derivatives" : {},
        "distributions" : {},
        "pitch_trim" : {
            "verbose" : True
        },
        "aero_center" : {},
        "export_stl" : {}
    }

    # Write new input to file
    altered_input_name = "unique_name.json"
    with open(altered_input_name, 'w') as new_input_handle:
        json.dump(input_dict, new_input_handle, indent=4)

    # Run MachUp
    sp.run([sys.executable, "-m", "machupX", altered_input_name], check=True)

    # Check the proper files have been created
    assert os.path.exists(altered_input_name.replace(".json", "_solve_forces.json"))
    assert os.path.exists(altered_input_name.replace(".json", "_derivatives.json"))
    assert os.path.exists(altered_input_name.replace(".json", "_distributions.csv"))
    assert os.path.exists(altered_input_name.replace(".json", "_pitch_trim.json"))
    assert os.path.exists(altered_input_name.replace(".json", "_aero_center.json"))
    assert os.path.exists(altered_input_name.replace(".json", ".stl"))

    # Cleanup
    os.remove(altered_input_name.replace(".json", "_solve_forces.json"))
    os.remove(altered_input_name.replace(".json", "_derivatives.json"))
    os.remove(altered_input_name.replace(".json", "_distributions.csv"))
    os.remove(altered_input_name.replace(".json", "_pitch_trim.json"))
    os.remove(altered_input_name.replace(".json", "_aero_center.json"))
    os.remove(altered_input_name.replace(".json", ".stl"))
    os.remove(altered_input_name)


if __name__=="__main__":
    test_main()
