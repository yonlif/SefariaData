from pymongo import MongoClient


DATABASE_NAME = "sefaria"

# Default local connection
client = MongoClient("mongodb://localhost:27017/")

# List available databases
# print(client.list_database_names())

# Select your restored database
db = client[DATABASE_NAME]

# List collections in it
print(sorted(db.list_collection_names()))

# Access a collection
collection = db["texts"]

# Query a document
example_person = collection.find_one()
print(example_person.keys())

doc = collection.count_documents({})
print(doc)
