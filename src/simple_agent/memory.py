import json
import os

MEMORY_FILE = "memory_store.json"


def save_memory(key, value):

    data = {}

    if os.path.exists(MEMORY_FILE):

        with open(MEMORY_FILE, "r") as f:
            data = json.load(f)

    data[key] = value

    with open(MEMORY_FILE, "w") as f:
        json.dump(data, f, indent=4)


def get_memory(key):

    if os.path.exists(MEMORY_FILE):

        with open(MEMORY_FILE, "r") as f:
            data = json.load(f)

        return data.get(key)

    return None


def all_memories():

    if os.path.exists(MEMORY_FILE):

        with open(MEMORY_FILE, "r") as f:
            return json.load(f)

    return {}

def search_memory(keyword):

    memories = all_memories()

    result = {}

    for key, value in memories.items():

        if keyword.lower() in str(value).lower():

            result[key] = value

    return result