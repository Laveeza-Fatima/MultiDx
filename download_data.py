from datasets import load_dataset

ds = load_dataset("zou-lab/MedCaseReasoning")
print(ds)
print(ds["train"].column_names)
print(ds["train"][0])

ds.save_to_disk("data/medcase")