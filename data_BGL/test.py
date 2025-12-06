import pickle

# Open the .pkl file in binary read mode
with open('wcl/session_train410.pkl', 'rb') as file:
    # Use pickle.load() to load the object from the .pkl file
    data = pickle.load(file)

print(data)

# lines = []
# for key, _ in data.items():
#     lines.append(data[key]['EventIds'])
# print(len(lines))

# for line in lines:
#     print(line)

# Now, the variable 'data' contains the object from the .pkl file
# print(data)
