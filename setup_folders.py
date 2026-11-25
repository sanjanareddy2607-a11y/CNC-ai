import os
folders = [
    "data/raw", "data/processed", "data/gcode_out",
    "src", "tables", "results", "paper",
]
for f in folders:
    os.makedirs(f, exist_ok=True)
print("Folders created")