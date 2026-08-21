
class SayHello:
    def __init__(self, msg):
        self.msg = msg


    def __call__(self, func):
        print(f"class wrapper {self.msg}")
        def wrapper(*args, **kwargs):
            print("inner")
            return func(*args, **kwargs)
        return wrapper
    

def sayhello(func):
    print("normal wrapper")
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper


@SayHello("加法")
def add(x,y):
    print("add func")
    return x + y


print("="*30)

@sayhello
def sub(x, y):
    print("sub func")
    return x - y

print("="*30)
print(add(1,3))
print("="*20)
print(sub(3,2))

print("="*20)

def test1(func):
    print("test1装饰器")
    def wrapper(*args):
        print("wrapper1 追加逻辑")
        return func(*args)
    print("test1 - end")
    return wrapper

def test2(func):
    print("test2装饰器")
    def wrapper(*args):
        print("wrapper2 追加逻辑")
        return func(*args)
    print("test2 = end")
    return wrapper

@test1
@test2
def add(x, y):
    return x + y

# test1(test2(add))(2,1)

print(add(2,1))

