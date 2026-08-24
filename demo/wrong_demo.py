
def test():
    pass


def test2(func):
    func()

test2(test)

from multiprocessing import Process

p = Process(target=test)

p.start()