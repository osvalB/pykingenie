import numpy as np
import pytest
import os

from pykingenie.octet import OctetExperiment

folder = "./test_files/"
frd_files = os.listdir(folder)

frd_files = [os.path.join(folder, file) for file in frd_files if file.endswith('.frd') and file.startswith('230309')]
fmf_file  = os.path.join(folder, '230309_ExpMethod.fmf')


def test_instance_creation():

    bli = OctetExperiment('test_octet')
    assert isinstance(bli, OctetExperiment), "The instance should be of type OctetExperiment."
    assert bli.name == "test_octet"

def test_import_str_file():

    bli = OctetExperiment('test_octet')
    bli.read_sensor_data(frd_files[0])

    assert len(bli.xs) > 0, "The xs array should not be empty after reading a single file."

def test_import_no_frd_files():

    bli = OctetExperiment('test_octet')
    bli.read_sensor_data(fmf_file)

    assert bli.xs is None, "The xs list should be still None when no .frd files are provided."

def test_different_metadata_value_err():

    err_file = './test_files/different_sensor_metadata.frd'
    bli = OctetExperiment('test_octet')

    with pytest.raises(ValueError):
        bli.read_sensor_data([err_file] + frd_files)

def test_import_file_with_no_loading_data():

    # Create an instance of OctetExperiment
    bli = OctetExperiment('test_octet')
    bli.read_sensor_data(frd_files)

    bli.df_steps.loc[bli.df_steps['Type'] == 'LOADING', 'Type'] = 'BASELINE'
    bli.generate_ligand_conc_df()

    assert len(bli.ligand_conc_df) > 0


def test_octet_unset_doses_allow_buffer_averaging_and_subtraction():
    bli = OctetExperiment()
    bli.read_sensor_data(sorted(frd_files))
    # Reproduce two buffer sensors whose Octet association records have
    # neither concentration set. The other sensors use the fallback field.
    for info in bli.step_info[5:7]:
        info["MolarConcentration"][:] = -1
        info["Concentration"][:] = -1
    bli.generate_ligand_conc_df()
    df = bli.ligand_conc_df
    assert df.loc[df.Sensor.isin(["F1", "G1"]), "Concentration_micromolar"].isna().all()
    assert (df.loc[df.Sensor == "H1", "Concentration_micromolar"] == 0).all()
    np.testing.assert_allclose(df.loc[df.Sensor == "A1", "Concentration_micromolar"], 0.13)

    sample = [y.copy() for y in bli.ys[0]]
    bli.average(["F1", "G1"], "blank_avg")
    blank = bli.ligand_conc_df.query("Sensor == 'blank_avg'")
    assert len(blank) == (bli.df_steps.Type == "ASSOC").sum()
    assert blank.Concentration_micromolar.isna().all()
    bli.subtraction(["A1"], "blank_avg")
    for i, y in enumerate(sample):
        expected = (bli.ys[5][i].astype(float) + bli.ys[6][i]) / 2
        np.testing.assert_allclose(bli.ys[-1][i], expected)
        np.testing.assert_allclose(bli.ys[0][i], y - expected)


def test_merge_consecutive_steps():

    # Create an instance of OctetExperiment
    bli = OctetExperiment('test_octet')

    bli.read_sensor_data(frd_files)

    x_ref      = bli.xs[0][2]
    x_to_merge = bli.xs[0][3]

    bli.merge_consecutive_steps(3,4)

    x_merged = bli.xs[0][2]

    assert all(np.concatenate((x_ref, x_to_merge)) == x_merged), "The consecutive steps should be merged correctly."

    # Test reading sensor data with a non-empty list (mocked)
    # This part would normally read files, but we can mock it for testing purposes
    # Here we assume that the method works correctly when provided with valid file paths

def test_merge_consecutive_steps_2():

    # Create an instance of OctetExperiment
    bli = OctetExperiment('test_octet')

    bli.read_sensor_data(frd_files)

    # modify t0 so t0 ref is higher than t0 to merge
    bli.xs[0][2] += 100

    x_ref      = bli.xs[0][2]
    x_to_merge = bli.xs[0][3]

    bli.merge_consecutive_steps(3,4)

    x_merged = bli.xs[0][2]

    assert all(np.concatenate((x_to_merge, x_ref)) == x_merged), "The consecutive steps should be merged correctly."

def test_merge_steps_by_name():

    # Create an instance of OctetExperiment
    bli = OctetExperiment('test_octet')

    bli.read_sensor_data(frd_files)

    # Merge consecutive steps by name
    bli.merge_consecutive_steps_by_name('Association')

    # Check if the xs list has been updated correctly
    assert len(bli.xs) > 0, "The xs list should not be empty after merging steps by name."

def test_read_sample_plate_info():

    # Create an instance of OctetExperiment
    bli = OctetExperiment('test_octet')

    bli.read_sensor_data(frd_files)

    # run read_sample_plate_info without a valid fmf file
    bli.read_sample_plate_info('test')

    assert not bli.sample_plate_loaded, "The sample plate should not be loaded when an invalid fmf file is provided."

    # Read the plate information
    bli.read_sample_plate_info(fmf_file)

    # Check if sample_row is not None
    assert bli.sample_row is not None, "The sample_row should not be None after reading plate info."

def test_subtract_experiment():
    
    # Create two instances of OctetExperiment
    bli1 = OctetExperiment('test_octet_1')
    bli2 = OctetExperiment('test_octet_2')

    bli1.read_sensor_data(frd_files[:4])
    bli2.read_sensor_data(frd_files[:4])

    bli1.subtract_experiment(bli2)

    assert len(bli1.ys) > 0, "The ys list should not be empty after subtraction."

    # The ys should be zero because both experiments are identical
    for step_data in bli1.ys:
        for sensor_data in step_data:
            assert all(sensor_data == 0), "The ys data should be zero after subtracting identical experiments."

def test_subtract_experiment_not_in_place():
    
    # Create two instances of OctetExperiment
    bli1 = OctetExperiment('test_octet_1')
    bli2 = OctetExperiment('test_octet_2')

    bli1.read_sensor_data(frd_files[:4])
    bli2.read_sensor_data(frd_files[:4])

    bli1.subtract_experiment(bli2, inplace=False)

    assert len(bli1.ys) > 0, "The ys list should not be empty after subtraction."

    # We should have 8 sensors now in bli1
    assert len(bli1.sensor_names) == 8, "The number of sensors should be doubled after subtraction in non-inplace mode."

    # The ys of the last four sensors should be zero because both experiments are identical
    for step_data in bli1.ys[-4:]:
        for sensor_data in step_data:
            assert all(sensor_data == 0), "The ys data should be zero after subtracting identical experiments."

    # The ys of the first four sensors should not be zero
    for step_data in bli1.ys[:4]:
        for sensor_data in step_data:
            assert not all(sensor_data == 0), "The ys data should not be zero for the original sensors."


def test_subtract_experiment_error_1():
    
    # Create two instances of OctetExperiment
    bli1 = OctetExperiment('test_octet_1')
    bli2 = OctetExperiment('test_octet_2')

    bli1.read_sensor_data(frd_files[:4])
    bli2.read_sensor_data(frd_files[:3])  # Different number of sensors to trigger error

    with pytest.raises(RuntimeError, match="Experiments have different number of sensors"):
        bli1.subtract_experiment(bli2)

def test_subtract_only_interaction():

# Create two instances of OctetExperiment
    bli1 = OctetExperiment('test_octet_1')
    bli2 = OctetExperiment('test_octet_2')

    bli1.read_sensor_data(frd_files[:4])
    bli2.read_sensor_data(frd_files[:4])  

    # Modifying time data in a step that is not association or dissociation does not produce an error
    bli2.xs[0][0] = bli2.xs[0][0] + 10  
    bli2.xs[0][1][2] *= 100

    bli1.subtract_experiment(bli2, only_interaction=True)

    # assert equal to zero, for assoc and dissoc phase
    interactions_ids = [i for i, step in enumerate(bli1.df_steps['Type']) if step in ['ASSOC', 'DISASSOC']]

    for sensor in range(4):
        for step_id in interactions_ids:
            sensor_data = bli1.ys[sensor][step_id]
            assert all(sensor_data == 0), "The ys data should be zero for interaction phases after subtraction."

def test_subtract_experiment_compatibility():
    
    # Create two instances of OctetExperiment
    bli1 = OctetExperiment('test_octet_1')
    bli2 = OctetExperiment('test_octet_2')

    bli1.read_sensor_data(frd_files[:4])
    bli2.read_sensor_data(frd_files[:4])  

    bli2.xs[0][0] = bli2.xs[0][0] + 10  # Modify time data to trigger only interaction compatibility

    # verify compatiblity only interaction
    are_compatible, status = bli1.find_experiments_compatibility(bli2)
    assert are_compatible
    assert status == "interaction"

def test_subtract_experiment_compatibility_many_to_one():
    
    # Create two instances of OctetExperiment
    bli1 = OctetExperiment('test_octet_1')
    bli2 = OctetExperiment('test_octet_2')

    bli1.read_sensor_data(frd_files[:4])
    bli2.read_sensor_data(frd_files[0])  

    bli2.xs[0][0] = bli2.xs[0][0] + 10  # Modify time data to trigger only interaction compatibility

    # verify compatiblity only interaction
    are_compatible, status = bli1.find_experiments_compatibility(bli2)
    assert are_compatible
    assert status == "interaction"

def test_convert_to_numbers():

    # Create an instance of OctetExperiment
    bli = OctetExperiment('test_octet')

    bli.read_sensor_data(frd_files)

    # List of entries in step info
    entries = ['Concentration', 'MolarConcentration', 'MolecularWeight', 'Temperature', 'StartTime',
               'AssayTime', 'FlowRate', 'ActualTime', 'CycleTime']

    # Change type to trigger exception
    bli.step_info[0]['Concentration'] = ['hello', 'world']

    bli.convert_to_numbers()

    assert all(bli.step_info[0]['Concentration'] == np.array([-1,-1]))

def test_guess_exp_compatibility():

    # Create two instances of OctetExperiment
    bli1 = OctetExperiment('test_octet_1')
    bli2 = OctetExperiment('test_octet_2')

    bli1.read_sensor_data(frd_files[:4])
    bli2.read_sensor_data(frd_files[:4])

    bool_status, compatibility_type = bli1.find_experiments_compatibility(bli2)

    assert bool_status is True, "The experiments should be compatible."
    assert compatibility_type == 'all', "The compatibility type should be 'all'."

    bli1.xs[0][0] *= 100

    bool_status, compatibility_type = bli1.find_experiments_compatibility(bli2)

    assert bool_status is True, "The experiments should be compatible after modifying the time data."
    assert compatibility_type == 'interaction', "The compatibility type should be 'interaction' after modifying the time data."

    # Modifying an interaction step (assoc or dissoc)
    idx = 11
    bli1.xs[0][idx] /= 100  

    assert bli1.df_steps['Type'].iloc[idx] == 'ASSOC'

    bool_status, compatibility_type = bli1.find_experiments_compatibility(bli2)

    assert bool_status is False, "The experiments should not be compatible after modifying another interaction step."
    assert compatibility_type == 'none', "The compatibility type should be 'none' after modifying an interaction step."

    # Remove one sensor from bli1 to trigger incompatibility
    bli1.sensor_names.pop()

    bool_status, compatibility_type = bli1.find_experiments_compatibility(bli2)

    assert bool_status is False, "The experiments should not be compatible after removing a sensor."
    assert compatibility_type == 'none', "The compatibility type should be 'none' after removing a sensor."

def test_guess_exp_compatibility_many_to_one():

    # Create two instances of OctetExperiment
    bli1 = OctetExperiment('test_octet_1')
    bli2 = OctetExperiment('test_octet_2')

    bli1.read_sensor_data(frd_files[:4])
    bli2.read_sensor_data(frd_files[0])

    bool_status, compatibility_type = bli1.find_experiments_compatibility(bli2)

    assert bool_status is True, "The experiments should be compatible."
    assert compatibility_type == 'all', "The compatibility type should be 'all'."

    bli1.xs[0][0] *= 100

    bool_status, compatibility_type = bli1.find_experiments_compatibility(bli2)

    assert bool_status is True, "The experiments should be compatible after modifying the time data."
    assert compatibility_type == 'interaction', "The compatibility type should be 'interaction' after modifying the time data."

    # Modifying an interaction step (assoc or dissoc)
    idx = 11
    bli1.xs[0][idx] /= 100  

    assert bli1.df_steps['Type'].iloc[idx] == 'ASSOC'

    bool_status, compatibility_type = bli1.find_experiments_compatibility(bli2)

    assert bool_status is False, "The experiments should not be compatible after modifying another interaction step."
    assert compatibility_type == 'none', "The compatibility type should be 'none' after modifying an interaction step."


def test_subtract_experiment_error_different_steps():

    # Create two instances of OctetExperiment
    bli1 = OctetExperiment('test_octet_1')
    bli2 = OctetExperiment('test_octet_2')

    bli1.read_sensor_data(frd_files[:4])
    bli2.read_sensor_data(frd_files[:4])

    # Change the ASSOC steps type of experiment 
    bli1.df_steps.loc[bli1.df_steps['Type'] == 'ASSOC', 'Type'] = 'CUSTOM'

    bool_status, compatibility_type = bli1.find_experiments_compatibility(bli2)

    assert bool_status is False, "The experiments should not be compatible after changing the ASSOC steps type."
    assert compatibility_type == 'none', "The compatibility type should be 'none' after changing the ASSOC steps type."

def test_error_different_time_lengths():

    # Create two instances of OctetExperiment
    bli1 = OctetExperiment('test_octet_1')
    bli2 = OctetExperiment('test_octet_2')

    bli1.read_sensor_data(frd_files[:4])
    bli2.read_sensor_data(frd_files[:4])

    # Modify the length of the x-data for one of the non-interaction steps
    idx = 3
    bli1.xs[0][idx] = bli1.xs[0][idx][:-1]  # Remove the last element
    
    bool_status, compatibility_type = bli1.find_experiments_compatibility(bli2)

    assert bool_status is True, "The experiments should still be compatible after modifying the length of a non-interaction step."
    assert compatibility_type == 'interaction', "The compatibility type should be 'interaction' after modifying the length of a non-interaction step."

    # Modify the length of the x-data for one of the interaction steps to check that it affects compatibility differently
    idx = 11
    bli1.xs[0][idx] = bli1.xs[0][idx][:-1]  # Remove the last element

    bool_status, compatibility_type = bli1.find_experiments_compatibility(bli2)

    assert bool_status is False, "The experiments should not be compatible after modifying the length of an interaction step."
    assert compatibility_type == 'none', "The compatibility type should be 'none' after modifying the length of an interaction step."
