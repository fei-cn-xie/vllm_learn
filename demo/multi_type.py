
class Animal:
    def __init__(self, name):
        self.name = name

    def speak(self):
        raise NotImplementedError("Subclasses must implement this method")


class Dog(Animal):
    def speak(self):
        return f"{self.name} says Woof!"

class Cat(Animal):
    def speak(self):
        return f"{self.name} says Meow!"


def make_sound(animal:Animal):
    print(animal.speak())


a1 = Animal("Generic Animal")
d1 = Dog("Doggy")
c1 = Cat("Kitty")

# make_sound(a1)  # This will raise NotImplementedError
make_sound(d1)  # Output: Doggy says Woof!
make_sound(c1)  # Output: Kitty says Meow!