import pickle

# Open the .pkl file in binary read mode
with open('data_BGL/bgl_0.0_tar/session_train.pkl', 'rb') as file:
    # Use pickle.load() to load the object from the .pkl file
    data = pickle.load(file)

# Get the keys of the dictionary
keys = list(data.keys())

# Calculate the split point, here using a 7:1 ratio
split_point = int(len(keys) * 7 / 8)

# Split the dictionary
dict_part1 = {key: data[key] for key in keys[:split_point]}
dict_part2 = {key: data[key] for key in keys[split_point:]}

# Save the two split dictionaries into new files
with open('data_BGL/retrain_data/percent/71/session_train.pkl', 'wb') as file_part1:
    pickle.dump(dict_part1, file_part1)

with open('data_BGL/retrain_data/percent/71/session_retrain.pkl', 'wb') as file_part2:
    pickle.dump(dict_part2, file_part2)
