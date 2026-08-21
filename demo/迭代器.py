names = ['zs','ls', 'ww']

print(names.__iter__().__next__())
print(iter(names).__next__())

its = iter(names)

for item in its:
    print(item)


print("="*30)


class Person:
    def __init__(self, name) -> None:
        self.name = name

    def __iter__(self):
        return PersonIterator()

class PersonIterator:

    def __iter__(self):
        return self

    def __next__(self):
        return self