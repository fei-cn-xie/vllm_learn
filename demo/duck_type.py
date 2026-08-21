
class Dog:
    def speak(self):
        print("Woof!")

class Cat:
    def speak(self):
        print("Meow!")

def make_sound(animal):
    animal.speak()  # This will raise an AttributeError if the animal doesn't have a speak method


d = Dog()
c = Cat()
make_sound(d)  # Output: Woof!
make_sound(c)