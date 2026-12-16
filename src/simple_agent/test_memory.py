from memory import save_memory
from memory import get_memory

save_memory(
    "name",
    "Varun"
)

save_memory(
    "college",
    "MVJ College of Engineering"
)

print(
    get_memory("name")
)

print(
    get_memory("college")
)
