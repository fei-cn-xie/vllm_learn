from abc import ABC, abstractmethod

class MustRun(ABC):

    @abstractmethod
    def run(self):
        pass



class Person(MustRun):

    def run(self):
        return "okk"


p = Person()

print(p.run())