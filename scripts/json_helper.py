import pandas as pd
import json

# Parse CSV into JSON
df = pd.read_csv("../data_samples/multiclass_descriptions.csv")
objects = {}
for index, row in df.iterrows():
    osc = row["osc"]
    objects[osc] = {}
    objects[osc]["initial_description"] = row["initial_description"]
    objects[osc]["transition_description"] = row["transition_description"]
    objects[osc]["finished_description"] = row["finished_description"]

json_string = json.dumps(objects, indent=4)
with open('../data_samples/multiclass_descriptions.json', 'w') as f:
    f.write(json_string)
